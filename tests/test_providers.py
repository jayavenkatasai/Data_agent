"""Local Ollama, Groq and OpenAI-compatible providers, exercised over httpx.MockTransport: no network, no extra
packages. The same gateway (cache, ledger, retries, fallback) sits on top of all of them."""

import json

import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from kp.common.settings import Settings
from kp.llm import embeddings as emb
from kp.llm import providers as pv
from kp.llm.gateway import LLMGateway
from kp.store.ops import OpsStore


class Out(BaseModel):
    concept_id: str | None
    confidence: float
    rationale: str = ""


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ollama_reply(content, **extra):
    return {"message": {"role": "assistant", "content": content}, **extra}


def _openai_reply(content, **usage):
    return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}


# -- which provider for which model string ---------------------------------------------------------

@pytest.mark.parametrize("model, name, base, bare", [
    ("ollama/llama3.1", "ollama", "http://localhost:11434", "llama3.1"),
    ("ollama_chat/qwen2.5:7b", "ollama", "http://localhost:11434", "qwen2.5:7b"),
    ("groq/llama-3.3-70b-versatile", "groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    ("anthropic/claude-sonnet-4-6", "litellm", "", "anthropic/claude-sonnet-4-6"),
    ("openai/gpt-4o-mini", "litellm", "", "openai/gpt-4o-mini"),  # no base URL -> LiteLLM, as before
])
def test_provider_follows_model_prefix(model, name, base, bare, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    p = pv.resolve_chat_provider(Settings(llm_model=model))
    assert (p.name, p.base_url, p.model) == (name, base, bare)


def test_openai_compatible_server_from_base_url():
    s = Settings(llm_model="openai/Meta-Llama-3-8B-Instruct", llm_api_base="http://vllm:8000/v1/", llm_api_key="k")
    p = pv.resolve_chat_provider(s)
    assert isinstance(p, pv.OpenAICompatibleProvider)
    assert (p.name, p.base_url, p.api_key) == ("openai", "http://vllm:8000/v1", "k")
    assert p.model == "Meta-Llama-3-8B-Instruct"


def test_explicit_provider_beats_prefix_and_honours_ollama_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    p = pv.resolve_chat_provider(Settings(llm_model="qwen2.5:7b", llm_provider="ollama"))
    assert isinstance(p, pv.OllamaProvider)
    assert (p.model, p.base_url) == ("qwen2.5:7b", "http://localhost:11434")
    p2 = pv.resolve_chat_provider(Settings(llm_model="qwen2.5:7b", llm_provider="ollama",
                                           llm_api_base="http://gpu-box:11434"))
    assert p2.base_url == "http://gpu-box:11434"


def test_groq_key_from_env_or_setting(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_env")
    assert pv.resolve_chat_provider(Settings(llm_model="groq/x")).api_key == "gsk_env"
    assert pv.resolve_chat_provider(Settings(llm_model="groq/x", llm_api_key="gsk_set")).api_key == "gsk_set"


# -- Ollama ----------------------------------------------------------------------------------------

def test_ollama_request_shape_and_reply():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, json=_ollama_reply('{"concept_id": "A", "confidence": 0.9}',
                                                      prompt_eval_count=12, eval_count=4))

    p = pv.OllamaProvider("llama3.1", "http://ollama:11434/", client=_client(handler))
    r = p.complete([{"role": "user", "content": "hi"}], 0.2, 30)
    assert seen["url"] == "http://ollama:11434/api/chat"
    assert seen["body"]["model"] == "llama3.1" and seen["body"]["format"] == "json"
    assert seen["body"]["stream"] is False and seen["body"]["options"] == {"temperature": 0.2}
    assert r.text.startswith('{"concept_id"') and (r.input_tokens, r.output_tokens, r.cost_usd) == (12, 4, 0.0)


def test_ollama_surfaces_the_server_error_text():
    def handler(_req):
        return httpx.Response(404, json={"error": "model 'nope' not found, try pulling it first"})

    with pytest.raises(pv.ProviderError, match="pulling it first") as ei:
        pv.OllamaProvider("nope", client=_client(handler)).complete([], 0, 5)
    assert ei.value.status == 404


def test_connection_failure_is_a_provider_error():
    def handler(req):
        raise httpx.ConnectError("connection refused", request=req)

    with pytest.raises(pv.ProviderError, match="ConnectError"):
        pv.OllamaProvider("llama3.1", client=_client(handler)).complete([], 0, 5)


# -- Groq / OpenAI-compatible ----------------------------------------------------------------------

def test_groq_sends_bearer_key_and_json_mode():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"] = str(req.url), req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=_openai_reply('{"ok": 1}', prompt_tokens=7, completion_tokens=3))

    p = pv.OpenAICompatibleProvider("llama-3.3-70b-versatile", pv.GROQ_DEFAULT_URL, "gsk_test", name="groq",
                                    client=_client(handler))
    r = p.complete([{"role": "user", "content": "hi"}], 0.0, 30)
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer gsk_test"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["model"] == "llama-3.3-70b-versatile"
    assert r.text == '{"ok": 1}' and (r.input_tokens, r.output_tokens) == (7, 3)


def test_json_mode_is_dropped_when_the_server_rejects_it():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown parameter: 'response_format'"}})
        return httpx.Response(200, json=_openai_reply("{}"))

    p = pv.OpenAICompatibleProvider("local", "http://lmstudio:1234/v1", client=_client(handler))
    assert p.complete([], 0, 5).text == "{}"
    assert len(bodies) == 2 and "response_format" not in bodies[1]
    assert p.json_mode is False  # remembered: the next call goes straight without it
    p.complete([], 0, 5)
    assert len(bodies) == 3


def test_rate_limit_carries_retry_after():
    def handler(_req):
        return httpx.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "rate limit"}})

    p = pv.OpenAICompatibleProvider("m", "http://x/v1", json_mode=False, client=_client(handler))
    with pytest.raises(pv.ProviderError) as ei:
        p.complete([], 0, 5)
    assert (ei.value.status, ei.value.retry_after) == (429, 2.0)


# -- the gateway on top of a local model -----------------------------------------------------------

def _gateway(tmp_path, model, provider):
    s = Settings(state_dir=tmp_path, llm_model=model, llm_max_retries=1)
    return LLMGateway(s, OpsStore(s.ops_url()), provider=provider)


def test_gateway_end_to_end_on_local_ollama(tmp_path):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        body = json.loads(req.content)
        assert body["messages"][0]["role"] == "system" and "JSON" in body["messages"][0]["content"]
        return httpx.Response(200, json=_ollama_reply('{"concept_id": "B", "confidence": 0.8}',
                                                      prompt_eval_count=20, eval_count=6))

    gw = _gateway(tmp_path, "ollama/llama3.1", pv.OllamaProvider("llama3.1", client=_client(handler)))
    assert gw.provider_name == "ollama" and gw.describe()["api_base"] == "http://localhost:11434"
    r = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r.value.concept_id == "B" and r.model == "ollama/llama3.1" and not r.cached
    r2 = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r2.cached and calls["n"] == 1
    usage = gw.ops.llm_usage()
    assert usage["calls"] == 2 and usage["cost_usd"] == 0.0  # local models cost nothing


def test_gateway_degrades_when_the_local_server_is_down(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)

    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    gw = _gateway(tmp_path, "ollama/llama3.1", pv.OllamaProvider("llama3.1", client=_client(handler)))
    r = gw.complete("choose_mapping", {}, Out, fallback=lambda: Out(concept_id="SAFE", confidence=0.1))
    assert r.value.concept_id == "SAFE" and r.model == "fallback-after-error"
    assert "ConnectError" in gw.last_error


def test_gateway_resolves_provider_from_settings(tmp_path):
    s = Settings(state_dir=tmp_path, llm_model="groq/llama-3.3-70b-versatile", llm_api_key="gsk")
    gw = LLMGateway(s, OpsStore(s.ops_url()))
    assert gw.describe() == {"model": "llama-3.3-70b-versatile", "provider": "groq",
                             "api_base": "https://api.groq.com/openai/v1", "json_mode": True, "timeout_s": 60.0}
    offline = LLMGateway(Settings(state_dir=tmp_path, _env_file=None), gw.ops)  # ignore a developer's .env
    assert offline.provider_name == "offline" and offline.describe()["provider"] == "offline"


# -- embeddings ------------------------------------------------------------------------------------

def test_ollama_embedder_normalises_and_learns_its_dimension():
    def handler(req):
        body = json.loads(req.content)
        assert str(req.url).endswith("/api/embed") and body["model"] == "nomic-embed-text"
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in body["input"]]})

    e = emb.OllamaEmbedder("nomic-embed-text", client=_client(handler))
    v = e.embed(["a", "b"])
    assert v.shape == (2, 2) and e.dim == 2 and e.name == "ollama/nomic-embed-text"
    assert np.allclose(v[0], [0.6, 0.8])
    assert e.embed([]).shape == (0, 2)


def test_openai_compatible_embedder():
    def handler(req):
        body = json.loads(req.content)
        assert str(req.url) == "http://vllm:8000/v1/embeddings" and req.headers["authorization"] == "Bearer k"
        rows = [{"index": i, "embedding": [0.0, 2.0]} for i, _ in enumerate(body["input"])]
        return httpx.Response(200, json={"data": rows[::-1]})  # out of order on purpose

    e = emb.OpenAICompatibleEmbedder("bge-m3", "http://vllm:8000/v1", "k", client=_client(handler))
    assert np.allclose(e.embed(["x"]), [[0.0, 1.0]]) and e.dim == 2 and e.name == "openai/bge-m3"


def test_build_embedder_follows_the_same_rules():
    assert isinstance(emb.build_embedder(Settings(_env_file=None)), emb.HashingEmbedder)
    assert isinstance(emb.build_embedder(Settings(embed_model="ollama/nomic-embed-text")), emb.OllamaEmbedder)
    local = emb.build_embedder(Settings(embed_model="openai/bge-m3", embed_api_base="http://vllm:8000/v1"))
    assert isinstance(local, emb.OpenAICompatibleEmbedder)
    assert isinstance(emb.build_embedder(Settings(embed_model="openai/text-embedding-3-small")), emb.LiteLLMEmbedder)
    with pytest.raises(ValueError, match="embeddings"):
        emb.build_embedder(Settings(embed_model="groq/anything"))

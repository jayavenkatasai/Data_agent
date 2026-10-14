"""Open-source models in-process (sentence-transformers embeddings, transformers chat models), exercised with fakes:
no network, no model download, torch is never imported. Covers routing from the model string, the embedder and
provider contracts, the gateway on top of a local model, and the search index's guard against an embedder change."""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from kp.common.settings import Settings
from kp.llm import embeddings as emb
from kp.llm import providers as pv
from kp.llm.gateway import LLMGateway
from kp.search.base import SearchDoc
from kp.search.memory import MemorySearch
from kp.store.ops import OpsStore

MODEL_ID = "BAAI/bge-small-en-v1.5"
CHAT_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class Out(BaseModel):
    concept_id: str | None
    confidence: float
    rationale: str = ""


def _settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)  # ignore a developer's .env


@pytest.fixture
def packages_present(monkeypatch):
    """Pretend the optional packages are importable so routing works without installing them (and never loads them)."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: types.SimpleNamespace(name=name))


@pytest.fixture
def packages_missing(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)


# -- fakes ------------------------------------------------------------------------------------------

class FakeSentenceTransformer:
    """What SentenceTransformerEmbedder needs from a model: ``encode`` and the dimension accessor."""

    def __init__(self, dim: int = 4, scale: float = 3.0, old_api: bool = False) -> None:
        self.dim, self.scale, self.calls = dim, scale, []
        if old_api:  # sentence-transformers < 6 only has the long name
            self.get_sentence_embedding_dimension = lambda: self.dim
        else:
            self.get_embedding_dimension = lambda: self.dim

    def encode(self, texts: list[str], **kw: Any) -> np.ndarray:
        self.calls.append((list(texts), kw))
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, t in enumerate(texts):
            out[i, len(t) % self.dim] = self.scale  # deliberately not unit length, and float64
        return out


class FakeTokenizer:
    def apply_chat_template(self, messages: list[dict[str, str]], add_generation_prompt: bool, tokenize: bool) -> list:
        assert add_generation_prompt and tokenize
        return [0] * sum(len(m["content"].split()) for m in messages)

    def encode(self, text: str, add_special_tokens: bool) -> list[str]:
        assert not add_special_tokens
        return text.split()


class FakePipeline:
    """A transformers text-generation pipeline: called with the messages list, answers one reply per call."""

    def __init__(self, replies: list[Any], tokenizer: Any = "default") -> None:
        self.replies, self.calls = list(replies), []
        self.tokenizer = FakeTokenizer() if tokenizer == "default" else tokenizer

    def __call__(self, messages: list[dict[str, str]], **kw: Any) -> list[dict[str, Any]]:
        self.calls.append(([dict(m) for m in messages], kw))
        return [{"generated_text": self.replies.pop(0)}]


# -- routing ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["hf/x", "st/x", "transformers/x", "HF/BAAI/bge-small-en-v1.5"])
def test_local_prefixes_select_the_transformers_provider(model):
    assert pv.detect_provider(model) == "transformers"
    assert pv.detect_provider(model, "http://localhost:8000/v1") == "transformers"  # a base URL changes nothing


def test_model_ids_keep_their_own_slash():
    assert pv.split_model(f"hf/{MODEL_ID}") == ("hf", MODEL_ID)
    assert pv.detect_provider(MODEL_ID) == "litellm"  # no prefix: not ours (a bare id needs KP_EMBED_PROVIDER)


def test_build_embedder_routes_hf_models_to_sentence_transformers(packages_present):
    e = emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}"))
    assert isinstance(e, emb.SentenceTransformerEmbedder)
    assert (e.name, e.model_id, e.device) == (f"hf/{MODEL_ID}", MODEL_ID, "cpu")
    assert emb.build_embedder(_settings(embed_model=f"st/{MODEL_ID}")).name == f"hf/{MODEL_ID}"  # one canonical name
    forced = emb.build_embedder(_settings(embed_model=MODEL_ID, embed_provider="transformers"))
    assert isinstance(forced, emb.SentenceTransformerEmbedder) and forced.model_id == MODEL_ID
    # device: KP_EMBED_DEVICE, else KP_LLM_DEVICE
    assert emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}", llm_device="mps")).device == "mps"
    both = _settings(embed_model=f"hf/{MODEL_ID}", llm_device="cpu", embed_device="cuda:0")
    assert emb.build_embedder(both).device == "cuda:0"


def test_resolve_chat_provider_routes_hf_models_to_transformers(packages_present):
    s = _settings(llm_model=f"hf/{CHAT_ID}", llm_max_tokens=123, llm_device="cuda")
    p = pv.resolve_chat_provider(s)
    assert isinstance(p, pv.TransformersProvider)
    assert (p.name, p.model, p.base_url) == ("transformers", CHAT_ID, "local")
    assert (p.max_new_tokens, p.device) == (123, "cuda")
    forced = pv.resolve_chat_provider(_settings(llm_model=CHAT_ID, llm_provider="transformers"))
    assert isinstance(forced, pv.TransformersProvider) and forced.model == CHAT_ID


def test_missing_optional_package_is_a_clear_install_hint(packages_missing):
    with pytest.raises(ImportError, match=r"local-embeddings"):
        emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}"))
    with pytest.raises(ImportError, match=r"local-llm"):
        pv.resolve_chat_provider(_settings(llm_model=f"hf/{CHAT_ID}"))


def test_settings_defaults_for_local_models():
    s = _settings()
    assert (s.llm_max_tokens, s.llm_device, s.embed_device) == (800, "cpu", "")


# -- the embedder on a fake model -------------------------------------------------------------------

def test_sentence_transformer_embedder_normalises_and_reports_its_dimension():
    model = FakeSentenceTransformer(dim=4)
    e = emb.SentenceTransformerEmbedder(MODEL_ID, model=model)
    assert e.name == f"hf/{MODEL_ID}" and e.dim == 4
    v = e.embed(["ab", "abcde"])
    assert v.shape == (2, 4) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)  # re-normalised even though the model returned length 3
    assert np.allclose(v[0], [0.0, 0.0, 1.0, 0.0]) and np.allclose(v[1], [0.0, 1.0, 0.0, 0.0])
    texts, kw = model.calls[0]
    assert texts == ["ab", "abcde"]
    assert kw == {"batch_size": 64, "normalize_embeddings": True, "convert_to_numpy": True}


def test_sentence_transformer_embedder_empty_input_and_old_accessor_name():
    e = emb.SentenceTransformerEmbedder(MODEL_ID, model=FakeSentenceTransformer(dim=6, old_api=True))
    assert e.embed([]).shape == (0, 6) and e.embed([]).dtype == np.float32
    assert e.dim == 6 and e.embed(["x"]).shape == (1, 6)


def test_one_sentence_transformer_per_model_and_device_per_process(monkeypatch, packages_present):
    made: list[tuple[str, str]] = []

    class Counting(FakeSentenceTransformer):
        def __init__(self, model_id: str, device: str) -> None:
            super().__init__(dim=3)
            made.append((model_id, device))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Counting))
    emb.load_sentence_transformer.cache_clear()
    try:
        a = emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}"))
        b = emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}"))
        assert made == []  # lazy: nothing loaded until it is needed
        assert a.embed(["x"]).shape == (1, 3) and b.dim == 3
        assert made == [(MODEL_ID, "cpu")]  # the second embedder reused the first instance
        emb.build_embedder(_settings(embed_model=f"hf/{MODEL_ID}", embed_device="cuda")).embed(["y"])
        assert made == [(MODEL_ID, "cpu"), (MODEL_ID, "cuda")]
    finally:
        emb.load_sentence_transformer.cache_clear()


# -- the provider on a fake pipeline ----------------------------------------------------------------

def test_transformers_provider_passes_the_chat_to_the_pipeline():
    pipe = FakePipeline(['{"concept_id": "A", "confidence": 0.9}'])
    p = pv.TransformersProvider(CHAT_ID, max_new_tokens=50, pipeline=pipe)
    messages = [{"role": "system", "content": "answer in JSON"}, {"role": "user", "content": "map cust_id please"}]
    r = p.complete(messages, 0.0, 30)
    sent, kw = pipe.calls[0]
    assert sent == messages  # the messages list itself: the pipeline applies the model's chat template
    assert kw == {"max_new_tokens": 50, "do_sample": False, "return_full_text": False}  # greedy: no temperature key
    assert r.text == '{"concept_id": "A", "confidence": 0.9}'
    assert (r.input_tokens, r.output_tokens, r.cost_usd) == (6, 4, 0.0)  # whitespace tokens of the fake tokenizer


@pytest.mark.parametrize("temperature, do_sample, expected", [(0.7, True, 0.7), (1e-9, True, 1e-3), (0.0, False, None)])
def test_transformers_provider_sampling_flags(temperature, do_sample, expected):
    pipe = FakePipeline(["{}"])
    pv.TransformersProvider(CHAT_ID, pipeline=pipe).complete([{"role": "user", "content": "hi"}], temperature, 5)
    kw = pipe.calls[0][1]
    assert kw["do_sample"] is do_sample and kw.get("temperature") == expected


def test_transformers_provider_without_a_tokenizer_reports_no_token_counts():
    p = pv.TransformersProvider(CHAT_ID, pipeline=FakePipeline(["{}"], tokenizer=None))
    r = p.complete([{"role": "user", "content": "hi"}], 0, 5)
    assert r.text == "{}" and (r.input_tokens, r.output_tokens, r.cost_usd) == (None, None, 0.0)


def test_generated_text_accepts_every_pipeline_output_shape():
    assert pv._generated_text([{"generated_text": "plain"}]) == "plain"
    full = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "reply"}]
    assert pv._generated_text([{"generated_text": full}]) == "reply"  # return_full_text=True shape
    assert pv._generated_text([]) == "" and pv._generated_text([{"generated_text": None}]) == ""


def test_pipeline_is_built_lazily_and_once(monkeypatch, packages_present):
    loads: list[tuple[str, str]] = []

    def fake_loader(model_id: str, device: str = "cpu") -> FakePipeline:
        loads.append((model_id, device))
        return FakePipeline(["{}", "{}"])

    monkeypatch.setattr(pv, "load_text_generation_pipeline", fake_loader)
    p = pv.resolve_chat_provider(_settings(llm_model=f"hf/{CHAT_ID}", llm_device="cuda:1"))
    assert loads == []
    p.complete([{"role": "user", "content": "a"}], 0, 5)
    p.complete([{"role": "user", "content": "b"}], 0, 5)
    assert loads == [(CHAT_ID, "cuda:1")]


# -- the gateway on top of a local model ------------------------------------------------------------

def _gateway(tmp_path, pipe: FakePipeline) -> LLMGateway:
    s = _settings(state_dir=tmp_path, llm_model=f"hf/{CHAT_ID}", llm_max_retries=1)
    return LLMGateway(s, OpsStore(s.ops_url()), provider=pv.TransformersProvider(CHAT_ID, pipeline=pipe))


def test_gateway_end_to_end_on_a_local_transformers_model(tmp_path):
    pipe = FakePipeline(['{"concept_id": "B", "confidence": 0.8}'])
    gw = _gateway(tmp_path, pipe)
    assert gw.provider_name == "transformers" and gw.describe()["api_base"] == "local"
    assert gw.describe()["model"] == CHAT_ID
    r = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r.value.concept_id == "B" and r.model == f"hf/{CHAT_ID}" and not r.cached
    messages = pipe.calls[0][0]
    assert messages[0]["role"] == "system" and "JSON" in messages[0]["content"]
    r2 = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r2.cached and len(pipe.calls) == 1
    usage = gw.ops.llm_usage()
    assert usage["calls"] == 2 and usage["cost_usd"] == 0.0  # local models cost nothing


def test_gateway_reprompts_a_local_model_that_answers_in_prose(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    pipe = FakePipeline(["Sure! The best concept is customer.", '{"concept_id": "C", "confidence": 0.7}'])
    r = _gateway(tmp_path, pipe).complete("choose_mapping", {}, Out, fallback=lambda: Out(concept_id=None,
                                                                                            confidence=0))
    assert r.value.concept_id == "C" and r.model == f"hf/{CHAT_ID}"
    second = pipe.calls[1][0]  # the retry carries the bad answer and the complaint, in chat form
    assert second[-2] == {"role": "assistant", "content": "Sure! The best concept is customer."}
    assert second[-1]["role"] == "user" and "invalid" in second[-1]["content"]


# -- the search index when the embedder changes -----------------------------------------------------

def _docs(ws: str, *ids: str) -> list[SearchDoc]:
    return [SearchDoc(i, ws, "field", f"text of {i}", {}) for i in ids]


def _vecs(n: int, dim: int) -> np.ndarray:
    return np.eye(n, dim, dtype=np.float32)


def test_search_index_explains_a_dimension_mismatch_instead_of_a_shape_error():
    idx = MemorySearch()
    idx.upsert(_docs("demo", "a", "b"), _vecs(2, 4))
    with pytest.raises(ValueError, match=r"built with 4-dimensional vectors but the embedder produces 3; "
                                         r"run `kp index demo` to rebuild"):
        idx.search("demo", "text", np.ones(3, dtype=np.float32))
    assert idx.search("demo", "text", np.ones(4, dtype=np.float32))  # same dimension still works


def test_search_index_dimension_mismatch_survives_a_snapshot(tmp_path):
    first = MemorySearch(tmp_path)  # built by the hashing embedder ...
    first.upsert(_docs("demo", "a"), _vecs(1, 8))
    first.save()
    second = MemorySearch(tmp_path)  # ... reopened by a process whose embedder is now hf/<model>
    with pytest.raises(ValueError, match="8-dimensional vectors but the embedder produces 2"):
        second.search("demo", "text", np.ones(2, dtype=np.float32))


def test_reindexing_with_a_new_embedder_drops_stale_vectors_of_that_workspace():
    idx = MemorySearch()
    idx.upsert(_docs("demo", "a", "b"), _vecs(2, 4))
    idx.upsert(_docs("other", "o"), _vecs(1, 4))
    idx.upsert(_docs("demo", "a"), _vecs(1, 3))  # kp index demo with a 3-dimensional embedder: b no longer exists
    assert [h.doc_id for h in idx.search("demo", "text", np.ones(3, dtype=np.float32))] == ["a"]
    assert idx.doc("b") is None
    assert [h.doc_id for h in idx.search("other", "text", np.ones(4, dtype=np.float32))] == ["o"]  # untouched


def test_snapshot_with_missing_or_corrupt_vectors_starts_empty(tmp_path):
    idx = MemorySearch(tmp_path)
    idx.upsert(_docs("demo", "a", "b"), _vecs(2, 4))
    idx.save()
    assert len(MemorySearch(tmp_path).search("demo", "text", np.ones(4, dtype=np.float32))) == 2

    (tmp_path / "search_vecs.npy").write_bytes(b"not a numpy file")
    assert MemorySearch(tmp_path).search("demo", "text", np.ones(4, dtype=np.float32)) == []

    np.save(tmp_path / "search_vecs.npy", _vecs(1, 4))  # one vector for two documents: an interrupted save
    assert MemorySearch(tmp_path).search("demo", "text", np.ones(4, dtype=np.float32)) == []

    (tmp_path / "search_vecs.npy").unlink()
    rebuilt = MemorySearch(tmp_path)
    assert rebuilt.search("demo", "text", np.ones(4, dtype=np.float32)) == []
    rebuilt.upsert(_docs("demo", "a"), _vecs(1, 4))  # kp index rebuilds it
    rebuilt.save()
    assert len(MemorySearch(tmp_path).search("demo", "text", np.ones(4, dtype=np.float32))) == 1

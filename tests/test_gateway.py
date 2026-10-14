import sys
import types

from pydantic import BaseModel

from kp.common.settings import Settings
from kp.llm.gateway import LLMGateway
from kp.store.ops import OpsStore


class Out(BaseModel):
    concept_id: str | None
    confidence: float
    rationale: str = ""


def _gw(tmp_path, model=""):
    s = Settings(state_dir=tmp_path, llm_model=model, llm_max_retries=1)
    return LLMGateway(s, OpsStore(s.ops_url()))


def test_offline_uses_fallback_and_records_ledger(tmp_path):
    gw = _gw(tmp_path)
    r = gw.complete("choose_mapping", {}, Out, fallback=lambda: Out(concept_id="A", confidence=0.5))
    assert r.value.concept_id == "A" and r.model == "offline-heuristic-v1"
    assert gw.ops.llm_usage()["calls"] == 1


def _fake_litellm(monkeypatch, replies):
    calls = {"n": 0}

    def completion(**kw):
        text = replies[min(calls["n"], len(replies) - 1)]
        calls["n"] += 1
        if isinstance(text, Exception):
            raise text
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)],
                                     usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    mod = types.SimpleNamespace(completion=completion, completion_cost=lambda **_: 0.0001)
    monkeypatch.setitem(sys.modules, "litellm", mod)
    return calls


def test_invalid_json_is_corrected_then_cached(tmp_path, monkeypatch):
    calls = _fake_litellm(monkeypatch, ["not json", '```json\n{"concept_id": "B", "confidence": 0.9}\n```'])
    gw = _gw(tmp_path, "fake/model")
    r1 = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r1.value.concept_id == "B" and calls["n"] == 2
    r2 = gw.complete("choose_mapping", {"x": 1}, Out, fallback=lambda: Out(concept_id=None, confidence=0))
    assert r2.cached and calls["n"] == 2  # served from cache, no new provider call
    assert gw.ops.llm_usage()["cache_hits"] == 1


def test_provider_outage_degrades_to_fallback(tmp_path, monkeypatch):
    _fake_litellm(monkeypatch, [TimeoutError("provider down")])
    gw = _gw(tmp_path, "fake/model")
    r = gw.complete("choose_mapping", {}, Out, fallback=lambda: Out(concept_id="SAFE", confidence=0.1))
    assert r.value.concept_id == "SAFE" and r.model == "fallback-after-error"

"""Google (Gemini API) embeddings: request shape, batching, normalisation, retries, key sources. Offline: the HTTP
layer is httpx's MockTransport."""

import json

import httpx
import numpy as np
import pytest

from kp.common.settings import Settings
from kp.llm import providers
from kp.llm.embeddings import GoogleEmbedder, build_embedder


class FakeGoogle:
    """Answers batchEmbedContents with deterministic, un-normalised vectors; records every request."""

    def __init__(self, dim: int = 768, fail_first: int = 0, status: int = 429) -> None:
        self.dim, self.calls, self.fail_first, self.status = dim, [], fail_first, status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.fail_first > 0:
            self.fail_first -= 1
            return httpx.Response(self.status, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"})
        body = json.loads(request.content)
        out = []
        for req in body["requests"]:
            text = req["content"]["parts"][0]["text"]
            dim = req.get("outputDimensionality") or self.dim
            vec = [float((hash(text) >> i) % 7 + 1) for i in range(dim)]  # never zero, never unit length
            out.append({"values": vec})
        return httpx.Response(200, json={"embeddings": out})


def make(fake: FakeGoogle, **kw) -> GoogleEmbedder:
    return GoogleEmbedder("gemini-embedding-001", "test-key", client=httpx.Client(transport=httpx.MockTransport(fake)),
                          **kw)


def test_request_shape_header_and_unit_vectors():
    fake = FakeGoogle()
    emb = make(fake)
    out = emb.embed(["customer segment", "order total", ""])
    assert out.shape == (3, 768) and emb.dim == 768 and emb.name == "google/gemini-embedding-001"
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    req = fake.calls[0]
    assert req.url.path.endswith("/models/gemini-embedding-001:batchEmbedContents") and "key" not in str(req.url)
    assert req.headers["x-goog-api-key"] == "test-key"
    body = json.loads(req.content)
    assert body["requests"][0] == {"model": "models/gemini-embedding-001",
                                   "content": {"parts": [{"text": "customer segment"}]},
                                   "taskType": "SEMANTIC_SIMILARITY", "outputDimensionality": 768}
    assert body["requests"][2]["content"]["parts"][0]["text"] == " "  # an empty text is never sent as empty


def test_batches_of_100_and_custom_dimension_and_task():
    fake = FakeGoogle()
    emb = make(fake, dim=1536, task_type="RETRIEVAL_DOCUMENT")
    out = emb.embed([f"text {i}" for i in range(250)])
    assert out.shape == (250, 1536) and len(fake.calls) == 3
    sizes = [len(json.loads(c.content)["requests"]) for c in fake.calls]
    assert sizes == [100, 100, 50]
    assert json.loads(fake.calls[0].content)["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert emb.embed([]).shape == (0, 1536)


def test_retries_on_429_then_succeeds_and_gives_up_on_400():
    fake = FakeGoogle(fail_first=2)
    emb = make(fake)
    assert emb.embed(["x"]).shape == (1, 768) and len(fake.calls) == 3
    bad = FakeGoogle(fail_first=5, status=400)
    with pytest.raises(providers.ProviderError):
        make(bad).embed(["x"])
    assert len(bad.calls) == 1  # a 400 is not retried
    exhausted = FakeGoogle(fail_first=10)
    with pytest.raises(providers.ProviderError):
        make(exhausted, retries=2).embed(["x"])
    assert len(exhausted.calls) == 3


def test_count_mismatch_is_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}]})

    emb = GoogleEmbedder("gemini-embedding-001", "k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(providers.ProviderError, match="1 embeddings for 2 texts"):
        emb.embed(["a", "b"])


def test_build_embedder_picks_google_from_the_prefix_and_finds_the_key(monkeypatch):
    for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_embedder(Settings(embed_model="google/gemini-embedding-001", _env_file=None))
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    emb = build_embedder(Settings(embed_model="google/gemini-embedding-001", embed_dim=3072,
                                  embed_task_type="RETRIEVAL_QUERY", _env_file=None))
    assert isinstance(emb, GoogleEmbedder) and emb.api_key == "from-env" and emb.dim == 3072
    assert emb.task_type == "RETRIEVAL_QUERY" and emb.model == "gemini-embedding-001"
    emb = build_embedder(Settings(embed_model="gemini/text-embedding-004", embed_api_key="explicit", _env_file=None))
    assert isinstance(emb, GoogleEmbedder) and emb.api_key == "explicit" and emb.name == "google/text-embedding-004"
    assert providers.detect_provider("google/gemini-embedding-001") == "google"
    assert providers.detect_provider("hf/BAAI/bge-small-en-v1.5") == "transformers"

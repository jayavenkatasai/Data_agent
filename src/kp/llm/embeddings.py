"""Embeddings. The offline HashingEmbedder needs no model or network: deterministic feature hashing
of words, word bigrams and character trigrams. Swap in a real model with KP_EMBED_MODEL: ``ollama/<model>`` for a
local Ollama, ``openai/<model>`` plus KP_EMBED_API_BASE for any OpenAI-compatible server, ``hf/<model-id>`` for an
open sentence-transformers model in this process, or a LiteLLM model string. ``build_embedder`` applies the same
provider rules as the chat gateway."""

from __future__ import annotations

import importlib.util
import os
import time
import zlib
from functools import lru_cache
from typing import Any, Protocol

import httpx
import numpy as np

from kp.common.settings import Settings
from kp.common.text import split_identifier
from kp.llm import providers


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hashing-v1"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _features(self, text: str) -> dict[str, float]:
        words = split_identifier(text)
        feats: dict[str, float] = {}
        for w in words:
            feats["w:" + w] = feats.get("w:" + w, 0.0) + 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                k = "c:" + padded[i:i + 3]
                feats[k] = feats.get(k, 0.0) + 0.25
        for a, b in zip(words, words[1:], strict=False):
            k = f"b:{a}_{b}"
            feats[k] = feats.get(k, 0.0) + 0.5
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f, w in self._features(t).items():
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += w if (h >> 31) & 1 == 0 else -w
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def _unit(vecs: list[list[float]] | np.ndarray, where: str) -> tuple[np.ndarray, int]:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise providers.ProviderError(f"{where} returned no embedding vectors")
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None), int(arr.shape[1])


class OllamaEmbedder:
    """Local Ollama embeddings (``ollama pull nomic-embed-text``) over the native ``/api/embed`` endpoint."""

    def __init__(self, model: str, base_url: str = providers.OLLAMA_DEFAULT_URL, batch_size: int = 64,
                 timeout: float = 120.0, client: httpx.Client | None = None) -> None:
        self.name, self.model, self.base_url = f"ollama/{model}", model, base_url.rstrip("/")
        self.batch_size, self.timeout, self._client, self.dim = batch_size, timeout, client, 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        url, vecs = f"{self.base_url}/api/embed", []
        for i in range(0, len(texts), self.batch_size):
            data = providers.post_json(self._client or providers.shared_client(), url,
                                       {"model": self.model, "input": texts[i:i + self.batch_size]}, self.timeout)
            vecs.extend(data.get("embeddings") or [])
        out, self.dim = _unit(vecs, url)
        return out


class OpenAICompatibleEmbedder:
    """``/embeddings`` on any OpenAI-compatible server (vLLM, LM Studio, LocalAI, OpenAI itself)."""

    def __init__(self, model: str, base_url: str, api_key: str = "", name: str = "openai", batch_size: int = 64,
                 timeout: float = 120.0, client: httpx.Client | None = None) -> None:
        self.name, self.model, self.base_url, self.api_key = f"{name}/{model}", model, base_url.rstrip("/"), api_key
        self.batch_size, self.timeout, self._client, self.dim = batch_size, timeout, client, 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url, vecs = f"{self.base_url}/embeddings", []
        for i in range(0, len(texts), self.batch_size):
            data = providers.post_json(self._client or providers.shared_client(), url,
                                       {"model": self.model, "input": texts[i:i + self.batch_size]}, self.timeout,
                                       headers)
            rows = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
            vecs.extend(d["embedding"] for d in rows)
        out, self.dim = _unit(vecs, url)
        return out


@lru_cache
def load_sentence_transformer(model_id: str, device: str = "cpu") -> Any:
    """One SentenceTransformer per (model, device) per process. The first call downloads the weights into the
    Hugging Face cache (``HF_HOME``); after that nothing leaves the machine."""
    from sentence_transformers import SentenceTransformer  # optional dependency, checked in __init__

    return SentenceTransformer(model_id, device=device)


class SentenceTransformerEmbedder:
    """Open embedding models in this process through sentence-transformers (``KP_EMBED_MODEL=hf/<model-id>``, e.g.
    ``hf/BAAI/bge-small-en-v1.5``). Optional dependency: ``pip install mini-kp[local-embeddings]``. The model is
    loaded on first use; ``model=`` injects a ready (or fake) one."""

    def __init__(self, model_id: str, device: str = "cpu", batch_size: int = 64, model: Any = None) -> None:
        self.name, self.model_id, self.device, self.batch_size = f"hf/{model_id}", model_id, device, batch_size
        self._model, self._dim = model, 0
        if model is None and importlib.util.find_spec("sentence_transformers") is None:
            raise ImportError(f"KP_EMBED_MODEL=hf/{model_id} needs the sentence-transformers package: "
                              "pip install -e \".[local-embeddings]\"")

    def _load(self) -> Any:
        if self._model is None:
            self._model = load_sentence_transformer(self.model_id, self.device)
        return self._model

    @property
    def dim(self) -> int:
        if not self._dim:
            model = self._load()  # sentence-transformers 6 renamed the accessor; older versions only have the long one
            size = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            self._dim = int(size() or 0)
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._load().encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True)
        out, self._dim = _unit(np.asarray(vecs, dtype=np.float32), self.name)  # re-normalise defensively
        return out


class GoogleEmbedder:
    """Google's Gemini embedding API (``google/gemini-embedding-001``, ``google/text-embedding-004``).

    ``batchEmbedContents`` takes up to 100 texts per call; the key travels in the ``x-goog-api-key`` header
    (never in the URL, so it never reaches a log). ``dim`` is the output dimensionality (768 by default: smaller
    indexes, the model is trained for truncation); ``task_type`` is SEMANTIC_SIMILARITY by default because the
    platform compares short texts with short texts (column names with concept names) as much as it retrieves.
    Vectors are re-normalised, which Google recommends for truncated outputs. 429 and 5xx answers are retried."""

    def __init__(self, model: str, api_key: str, base_url: str = providers.GOOGLE_DEFAULT_URL, dim: int = 0,
                 task_type: str = "SEMANTIC_SIMILARITY", batch_size: int = 100, timeout: float = 120.0,
                 client: httpx.Client | None = None, retries: int = 3) -> None:
        if not api_key:
            raise ValueError("Google embeddings need GOOGLE_API_KEY (or GEMINI_API_KEY) in the environment or .env, "
                             "or KP_EMBED_API_KEY")
        self.name, self.model, self.base_url, self.api_key = f"google/{model}", model, base_url.rstrip("/"), api_key
        self.task_type, self.batch_size, self.timeout, self._client = task_type, batch_size, timeout, client
        self.retries, self.dim = retries, dim or 768

    def _post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        client = self._client or providers.shared_client()
        headers = {"x-goog-api-key": self.api_key}
        for attempt in range(self.retries + 1):
            try:
                return providers.post_json(client, url, body, self.timeout, headers=headers)
            except providers.ProviderError as exc:
                status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
                if attempt >= self.retries or status not in {429, 500, 502, 503, 504}:
                    raise
                wait = getattr(exc, "retry_after", None) or float(2 ** attempt)
                time.sleep(min(wait, 30.0))
        raise providers.ProviderError(f"gave up calling {url}")  # pragma: no cover - loop always returns/raises

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            body = {"requests": [{"model": f"models/{self.model}", "content": {"parts": [{"text": t or " "}]},
                                  "taskType": self.task_type, "outputDimensionality": self.dim} for t in chunk]}
            data = self._post(url, body)
            embs = data.get("embeddings") or []
            if len(embs) != len(chunk):
                raise providers.ProviderError(f"{url} returned {len(embs)} embeddings for {len(chunk)} texts")
            vecs.extend(list(e.get("values") or []) for e in embs)
        out, self.dim = _unit(vecs, url)
        return out


class LiteLLMEmbedder:  # pragma: no cover - needs a provider
    def __init__(self, model: str, batch_size: int = 64, api_base: str = "", api_key: str = "") -> None:
        self.name, self.model, self.batch_size, self.dim = model, model, batch_size, 0
        self.api_base, self.api_key = api_base, api_key

    def embed(self, texts: list[str]) -> np.ndarray:
        import litellm

        extra = {k: v for k, v in (("api_base", self.api_base), ("api_key", self.api_key)) if v}
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = litellm.embedding(model=self.model, input=texts[i:i + self.batch_size], **extra)
            vecs.extend(d["embedding"] for d in resp["data"])
        out, self.dim = _unit(vecs, self.model)
        return out


def build_embedder(settings: Settings) -> Embedder:
    """Same rules as the chat gateway: the prefix picks the provider unless KP_EMBED_PROVIDER forces one."""
    model = settings.embed_model
    if not model:
        return HashingEmbedder()
    from kp.llm.gateway import load_provider_keys  # lazy: gateway imports providers; keeps this module import-light

    load_provider_keys()  # OPENAI_API_KEY & co. that live only in .env (Settings itself reads KP_* only)
    kind = settings.embed_provider
    if kind == "auto":
        kind = providers.detect_provider(model, settings.embed_api_base)
    prefix, bare = providers.split_model(model)
    timeout = max(settings.llm_timeout_s, 120.0)
    if kind == "ollama":
        name = bare if prefix in providers.OLLAMA_PREFIXES else model
        return OllamaEmbedder(name, providers.ollama_url(settings.embed_api_base), timeout=timeout)
    if kind == "openai":
        key = settings.embed_api_key or os.environ.get("OPENAI_API_KEY", "")
        return OpenAICompatibleEmbedder(bare if prefix == "openai" else model,
                                        settings.embed_api_base or providers.OPENAI_DEFAULT_URL, key, timeout=timeout)
    if kind == "transformers":
        model_id = bare if prefix in providers.TRANSFORMERS_PREFIXES else model
        return SentenceTransformerEmbedder(model_id, device=settings.embed_device or settings.llm_device)
    if kind == "google":
        key = settings.embed_api_key or os.environ.get("GOOGLE_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
        return GoogleEmbedder(bare if prefix in providers.GOOGLE_PREFIXES else model, key,
                              settings.embed_api_base or providers.GOOGLE_DEFAULT_URL, dim=settings.embed_dim,
                              task_type=settings.embed_task_type or "SEMANTIC_SIMILARITY", timeout=timeout)
    if kind == "groq":
        raise ValueError("Groq serves no embeddings: set KP_EMBED_MODEL to ollama/<model> (e.g. nomic-embed-text), "
                         "hf/<model-id> (e.g. hf/BAAI/bge-small-en-v1.5), a model on an OpenAI-compatible "
                         "server, or leave it empty for the hashing embedder")
    return LiteLLMEmbedder(model, api_base=settings.embed_api_base, api_key=settings.embed_api_key)

"""LLM providers behind the gateway. Every model is reached one of three ways:

* ``ollama``  - a local Ollama server (``KP_LLM_MODEL=ollama/<model>``). Plain HTTP, no API key, no extra
                package, and prompts never leave the machine.
* ``openai``  - any server that speaks the OpenAI chat-completions protocol: Groq (``groq/<model>``) and,
                with ``KP_LLM_API_BASE``, vLLM, LM Studio, llama.cpp, LocalAI, Together, OpenRouter, ...
                Plain HTTP as well.
* ``litellm`` - everything else (Anthropic, OpenAI, Bedrock, Vertex, ...) through the optional LiteLLM
                package (``pip install mini-kp[llm]``).
* ``transformers`` - an open model loaded in this process with Hugging Face ``transformers``
                (``KP_LLM_MODEL=hf/<model-id>``, ``pip install mini-kp[local-llm]``). No server at all; slow on CPU.

``resolve_chat_provider`` picks one from ``KP_LLM_PROVIDER`` or, in ``auto`` mode, from the model prefix."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import httpx

from kp.common.settings import Settings

OLLAMA_DEFAULT_URL = "http://localhost:11434"
GROQ_DEFAULT_URL = "https://api.groq.com/openai/v1"
OPENAI_DEFAULT_URL = "https://api.openai.com/v1"
OLLAMA_PREFIXES = ("ollama", "ollama_chat")
TRANSFORMERS_PREFIXES = ("hf", "st", "transformers")  # hf/BAAI/bge-small-en-v1.5: the id keeps its own slash
GOOGLE_PREFIXES = ("google", "gemini")  # google/gemini-embedding-001: the Gemini API (embeddings)
GOOGLE_DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta"
LOCAL_URL = "local"  # what in-process providers report as their base_url

Message = dict[str, str]


class ProviderError(RuntimeError):
    """Transport or HTTP failure. The gateway retries these and finally degrades to its fallback."""

    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


@dataclass
class ChatReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class ChatProvider(Protocol):
    name: str
    model: str
    base_url: str

    def complete(self, messages: list[Message], temperature: float, timeout: float) -> ChatReply: ...


@lru_cache
def shared_client() -> httpx.Client:
    """One pooled HTTP client per process for the direct-HTTP providers."""
    return httpx.Client()


def split_model(model: str) -> tuple[str, str]:
    """``"ollama/llama3.1" -> ("ollama", "llama3.1")``; a bare model name has an empty prefix."""
    prefix, sep, rest = model.partition("/")
    return (prefix.lower(), rest) if sep and rest else ("", model)


def detect_provider(model: str, api_base: str = "") -> str:
    prefix, _ = split_model(model)
    if prefix in OLLAMA_PREFIXES:
        return "ollama"
    if prefix in TRANSFORMERS_PREFIXES:
        return "transformers"
    if prefix in GOOGLE_PREFIXES:
        return "google"
    if prefix == "groq":
        return "groq"
    if prefix == "openai" and api_base:  # openai/<model> without a base URL keeps going through LiteLLM
        return "openai"
    return "litellm"


def ollama_url(raw: str = "") -> str:
    """``KP_LLM_API_BASE``, else Ollama's own ``OLLAMA_HOST`` convention (may lack a scheme), else localhost."""
    url = (raw or os.environ.get("OLLAMA_HOST", "")).strip() or OLLAMA_DEFAULT_URL
    if "://" not in url:
        url = "http://" + url
    return url.replace("://0.0.0.0", "://localhost").rstrip("/")


def _error_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:300]
    err = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(err, dict):
        err = err.get("message") or json.dumps(err)
    return str(err)[:300]


def post_json(client: httpx.Client, url: str, body: dict[str, Any], timeout: float,
              headers: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        resp = client.post(url, json=body, timeout=timeout, headers=headers or {})
    except httpx.HTTPError as exc:
        raise ProviderError(f"{type(exc).__name__} calling {url}: {exc}") from exc
    if resp.status_code >= 400:
        ra = resp.headers.get("retry-after", "")
        retry_after = float(ra) if ra.replace(".", "", 1).isdigit() else None
        raise ProviderError(f"HTTP {resp.status_code} from {url}: {_error_text(resp)}", resp.status_code, retry_after)
    try:
        data = resp.json()
    except ValueError as exc:
        raise ProviderError(f"non-JSON response from {url}: {resp.text[:200]}") from exc
    if not isinstance(data, dict):
        raise ProviderError(f"unexpected response shape from {url}")
    return data


class OllamaProvider:
    """Local Ollama over its native chat API. ``format: json`` makes the model emit a JSON object only."""

    name = "ollama"

    def __init__(self, model: str, base_url: str = OLLAMA_DEFAULT_URL, json_mode: bool = True,
                 client: httpx.Client | None = None) -> None:
        self.model, self.base_url, self.json_mode = model, base_url.rstrip("/"), json_mode
        self._client = client

    def complete(self, messages: list[Message], temperature: float, timeout: float) -> ChatReply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                "options": {"temperature": temperature}}
        if self.json_mode:
            body["format"] = "json"
        data = post_json(self._client or shared_client(), f"{self.base_url}/api/chat", body, timeout)
        return ChatReply(text=str((data.get("message") or {}).get("content") or ""),
                         input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"),
                         cost_usd=0.0)


class OpenAICompatibleProvider:
    """Groq and every server that speaks the OpenAI chat-completions protocol (vLLM, LM Studio, llama.cpp, ...)."""

    def __init__(self, model: str, base_url: str, api_key: str = "", name: str = "openai",
                 json_mode: bool = True, client: httpx.Client | None = None) -> None:
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.name, self.json_mode, self._client = name, json_mode, client

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def complete(self, messages: list[Message], temperature: float, timeout: float) -> ChatReply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        url, client = f"{self.base_url}/chat/completions", self._client or shared_client()
        if self.json_mode:
            try:
                data = post_json(client, url, {**body, "response_format": {"type": "json_object"}}, timeout,
                                 self._headers())
            except ProviderError as exc:
                if exc.status != 400:
                    raise
                # The prompt already demands JSON, so a server that rejects response_format still works without it.
                if "response_format" in str(exc):
                    self.json_mode = False
                data = post_json(client, url, body, timeout, self._headers())
        else:
            data = post_json(client, url, body, timeout, self._headers())
        choice = (data.get("choices") or [{}])[0]
        text = str((choice.get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        return ChatReply(text, usage.get("prompt_tokens"), usage.get("completion_tokens"), self._cost(usage))

    def _cost(self, usage: dict[str, Any]) -> float | None:
        if self.name != "groq" or not usage:
            return None
        try:  # LiteLLM ships a price table; use it when it happens to be installed
            import litellm

            p_in, p_out = litellm.cost_per_token(model=f"groq/{self.model}",
                                                 prompt_tokens=usage.get("prompt_tokens") or 0,
                                                 completion_tokens=usage.get("completion_tokens") or 0)
            return float(p_in + p_out)
        except Exception:  # noqa: BLE001 - litellm missing or model not in its price table
            return None


class LiteLLMProvider:
    """Any LiteLLM model string. Optional dependency: ``pip install mini-kp[llm]``."""

    name = "litellm"

    def __init__(self, model: str, base_url: str = "", api_key: str = "") -> None:
        self.model, self.base_url, self.api_key = model, base_url, api_key

    def complete(self, messages: list[Message], temperature: float, timeout: float) -> ChatReply:
        import litellm

        extra: dict[str, Any] = {}
        if self.base_url:
            extra["api_base"] = self.base_url
        if self.api_key:
            extra["api_key"] = self.api_key
        resp = litellm.completion(model=self.model, messages=messages, temperature=temperature, timeout=timeout,
                                  num_retries=1, **extra)
        text = resp.choices[0].message.content or ""
        try:
            cost: float | None = float(litellm.completion_cost(completion_response=resp))
        except Exception:  # noqa: BLE001 - unknown pricing for some models
            cost = None
        usage = getattr(resp, "usage", None)
        return ChatReply(text, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None), cost)


@lru_cache
def load_text_generation_pipeline(model_id: str, device: str = "cpu") -> Any:
    """One ``transformers`` text-generation pipeline per (model, device) per process. The first call downloads the
    weights into the Hugging Face cache (``HF_HOME``); after that nothing leaves the machine."""
    import inspect

    from transformers import pipeline  # optional dependency, checked by TransformersProvider.__init__

    dtype_arg = "dtype" if "dtype" in inspect.signature(pipeline).parameters else "torch_dtype"  # renamed in v5
    return pipeline("text-generation", model=model_id, device_map=device, **{dtype_arg: "auto"})


def _generated_text(output: Any) -> str:
    """The new assistant text from a pipeline result, whichever shape this transformers version returns."""
    item = output[0] if isinstance(output, list) and output else output
    text = item.get("generated_text", "") if isinstance(item, dict) else item
    if isinstance(text, list):  # return_full_text=True shape: the whole chat, reply last
        text = text[-1].get("content", "") if text and isinstance(text[-1], dict) else ""
    return str(text or "")


class TransformersProvider:
    """An open chat model running inside this process through Hugging Face ``transformers``.

    Optional dependency: ``pip install mini-kp[local-llm]``. The chat template of the model is applied by passing
    the messages list to the pipeline. There is no JSON mode: the prompt asks for JSON and the gateway re-prompts
    on an invalid answer. ``timeout`` cannot interrupt in-process generation; ``KP_LLM_MAX_TOKENS`` bounds it."""

    name = "transformers"

    def __init__(self, model: str, max_new_tokens: int = 800, device: str = "cpu",
                 pipeline: Any = None) -> None:
        self.model, self.base_url = model, LOCAL_URL
        self.max_new_tokens, self.device, self._pipe = max_new_tokens, device, pipeline
        if pipeline is None and importlib.util.find_spec("transformers") is None:
            raise ImportError(f"KP_LLM_MODEL=hf/{model} needs the transformers package: "
                              "pip install -e \".[local-llm]\"")

    def _pipeline(self) -> Any:
        if self._pipe is None:
            self._pipe = load_text_generation_pipeline(self.model, self.device)
        return self._pipe

    def complete(self, messages: list[Message], temperature: float, timeout: float) -> ChatReply:
        pipe = self._pipeline()
        sampling = temperature > 0
        kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "do_sample": sampling,
                                  "return_full_text": False}
        if sampling:
            kwargs["temperature"] = max(temperature, 1e-3)
        text = _generated_text(pipe(messages, **kwargs))
        n_in, n_out = self._count_tokens(getattr(pipe, "tokenizer", None), messages, text)
        return ChatReply(text, n_in, n_out, cost_usd=0.0)

    @staticmethod
    def _count_tokens(tok: Any, messages: list[Message], text: str) -> tuple[int | None, int | None]:
        """Prompt/completion lengths from the pipeline tokenizer (cheap); None when it cannot tell."""
        if tok is None:
            return None, None
        try:
            prompt_ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            if isinstance(prompt_ids, dict):  # newer tokenizers return a BatchEncoding
                prompt_ids = prompt_ids["input_ids"]
            return len(prompt_ids), len(tok.encode(text, add_special_tokens=False))
        except Exception:  # noqa: BLE001 - a tokenizer without a chat template, or a fake one
            return None, None


def resolve_chat_provider(settings: Settings, client: httpx.Client | None = None) -> ChatProvider:
    kind = settings.llm_provider
    if kind == "auto":
        kind = detect_provider(settings.llm_model, settings.llm_api_base)
    prefix, bare = split_model(settings.llm_model)
    if kind == "ollama":
        model = bare if prefix in OLLAMA_PREFIXES else settings.llm_model
        return OllamaProvider(model, ollama_url(settings.llm_api_base), settings.llm_json_mode, client)
    if kind == "groq":
        model = bare if prefix == "groq" else settings.llm_model
        key = settings.llm_api_key or os.environ.get("GROQ_API_KEY", "")
        return OpenAICompatibleProvider(model, settings.llm_api_base or GROQ_DEFAULT_URL, key, "groq",
                                        settings.llm_json_mode, client)
    if kind == "openai":
        model = bare if prefix == "openai" else settings.llm_model
        key = settings.llm_api_key or os.environ.get("OPENAI_API_KEY", "")
        return OpenAICompatibleProvider(model, settings.llm_api_base or OPENAI_DEFAULT_URL, key, "openai",
                                        settings.llm_json_mode, client)
    if kind == "transformers":
        model = bare if prefix in TRANSFORMERS_PREFIXES else settings.llm_model
        return TransformersProvider(model, settings.llm_max_tokens, settings.llm_device)
    return LiteLLMProvider(settings.llm_model, settings.llm_api_base, settings.llm_api_key)

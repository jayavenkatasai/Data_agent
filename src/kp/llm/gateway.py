"""One entry point for every LLM call: versioned prompts, structured output validation,
response caching, retries, cost/latency ledger, and graceful degradation to a deterministic
fallback when no model is configured or the provider fails.

The model itself is reached through a provider (local Ollama, Groq, any OpenAI-compatible server, or LiteLLM
for everything else); see ``kp.llm.providers``."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Generic, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from kp.common.observability import get_logger, log, span
from kp.common.settings import Settings
from kp.llm.providers import ChatProvider, ProviderError, resolve_chat_provider
from kp.store.ops import OpsStore

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)
PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_provider_keys() -> None:
    """Export provider keys from the project's .env into the process environment.

    Settings only reads KP_* variables from .env; provider keys (GROQ_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY,
    ...) are looked up in the environment by the providers and by LiteLLM. Without this, a key that sits only in
    .env is never sent and the provider answers 401. Existing environment variables are never overridden."""
    try:
        import os

        from dotenv import dotenv_values

        for key, value in (dotenv_values(".env") or {}).items():
            # KP_* settings keep going through Settings (so tests can disable the file); only provider keys are
            # exported, and never over something already in the environment
            if value and not key.upper().startswith("KP_") and key not in os.environ:
                os.environ[key] = value
    except Exception:  # noqa: BLE001 - python-dotenv missing or unreadable file: keys must come from the env
        return


class Prompt(BaseModel):
    id: str
    version: str
    system: str
    user: str
    temperature: float = 0.0
    output_hint: str = ""


class PromptRegistry:
    """Prompts live in versioned YAML files; domain packs may override a prompt by id."""

    def __init__(self, dirs: list[Path] | None = None) -> None:
        self._prompts: dict[str, Prompt] = {}
        for d in [PROMPTS_DIR, *(dirs or [])]:
            for f in sorted(Path(d).glob("*.yaml")):
                p = Prompt.model_validate(yaml.safe_load(f.read_text()))
                self._prompts[p.id] = p

    def get(self, prompt_id: str) -> Prompt:
        return self._prompts[prompt_id]


@dataclass
class LLMResult(Generic[T]):
    value: T
    prompt_id: str
    prompt_version: str
    model: str
    cached: bool

    @property
    def provenance(self) -> dict[str, Any]:
        return {"prompt": f"{self.prompt_id}@{self.prompt_version}", "model": self.model}


def _extract_json(text: str) -> str:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end != -1 else text


class LLMGateway:
    def __init__(self, settings: Settings, ops: OpsStore, registry: PromptRegistry | None = None,
                 provider: ChatProvider | None = None) -> None:
        self.settings, self.ops = settings, ops
        self.registry = registry or PromptRegistry()
        if provider is None and settings.llm_model:
            load_provider_keys()
        # Resolved up front so a misconfigured provider fails loudly at start-up rather than mid-pipeline.
        self.provider: ChatProvider | None = provider or (resolve_chat_provider(settings) if settings.llm_model
                                                          else None)
        self.last_error = ""
        # An authentication failure (401/403) is not transient: after one, this gateway answers from the
        # fallback immediately instead of paying the retry delays on every call. Fix the key and restart.
        self.disabled_reason = ""

    @property
    def online(self) -> bool:
        return bool(self.settings.llm_model)

    @property
    def model_name(self) -> str:
        return self.settings.llm_model or "offline-heuristic-v1"

    @property
    def provider_name(self) -> str:
        return self.provider.name if self.provider else "offline"

    def describe(self) -> dict[str, Any]:
        """What `kp llm-check` and /readyz report."""
        if self.provider is None:
            return {"model": self.model_name, "provider": "offline", "api_base": ""}
        out = {"model": self.provider.model, "provider": self.provider.name, "api_base": self.provider.base_url,
               "json_mode": getattr(self.provider, "json_mode", None), "timeout_s": self.settings.llm_timeout_s}
        if self.disabled_reason:
            out["error"] = self.disabled_reason
        return out

    def complete(self, prompt_id: str, variables: dict[str, Any], schema: type[T],
                 fallback: Callable[[], T]) -> LLMResult[T]:
        prompt = self.registry.get(prompt_id)
        system = Template(prompt.system).safe_substitute({k: str(v) for k, v in variables.items()})
        user = Template(prompt.user).safe_substitute({k: str(v) for k, v in variables.items()})
        model = self.model_name
        key = hashlib.sha256(json.dumps([model, prompt.id, prompt.version, system, user]).encode()).hexdigest()
        base = {"prompt_id": prompt.id, "prompt_version": prompt.version, "model": model}

        cached = self.ops.cache_get(key) if self.online else None
        if cached is not None:
            try:
                value = schema.model_validate_json(cached)
                self.ops.record_llm_call(**base, cache_hit=1, latency_ms=0, ok=1)
                return LLMResult(value, prompt.id, prompt.version, model, True)
            except ValidationError:
                pass

        if not self.online or self.disabled_reason:
            t0 = time.perf_counter()
            value = fallback()
            self.ops.record_llm_call(**base, cache_hit=0, latency_ms=int((time.perf_counter() - t0) * 1000),
                                     cost_usd=0.0, ok=1 if not self.disabled_reason else 0,
                                     error=self.disabled_reason or None)
            return LLMResult(value, prompt.id, prompt.version,
                             "fallback-after-error" if self.disabled_reason else model, False)

        with span("llm.complete", prompt=prompt.id, model=model, provider=self.provider_name):
            return self._call_provider(prompt, system, user, schema, fallback, key, base)

    def _call_provider(self, prompt: Prompt, system: str, user: str, schema: type[T],
                       fallback: Callable[[], T], key: str, base: dict[str, Any]) -> LLMResult[T]:
        assert self.provider is not None
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system + "\nRespond with ONLY a JSON object, no prose. Shape: "
             + prompt.output_hint},
            {"role": "user", "content": user},
        ]
        last_error, retry_after = "", 0.0
        for attempt in range(self.settings.llm_max_retries + 1):
            t0 = time.perf_counter()
            try:
                reply = self.provider.complete(messages, prompt.temperature, self.settings.llm_timeout_s)
                value = schema.model_validate_json(_extract_json(reply.text))
                self.ops.record_llm_call(**base, cache_hit=0, latency_ms=int((time.perf_counter() - t0) * 1000),
                                         input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                                         cost_usd=reply.cost_usd, ok=1)
                self.ops.cache_put(key, value.model_dump_json())
                self.last_error = ""
                return LLMResult(value, prompt.id, prompt.version, self.settings.llm_model, False)
            except ValidationError as exc:  # model answered, but not in the right shape: show it and tell it why
                last_error = str(exc)[:500]
                messages.append({"role": "assistant", "content": reply.text})
                messages.append({"role": "user", "content": f"Your JSON was invalid: {last_error}. Fix it."})
            except ProviderError as exc:  # HTTP/transport failure of a direct provider
                last_error, retry_after = str(exc)[:500], exc.retry_after or 0.0
                if exc.status in (401, 403):  # a bad key will not get better by retrying
                    self.disabled_reason = last_error
                    self.ops.record_llm_call(**base, cache_hit=0,
                                             latency_ms=int((time.perf_counter() - t0) * 1000), ok=0,
                                             error=last_error)
                    break
            except Exception as exc:  # noqa: BLE001 - provider/network failure
                last_error = f"{type(exc).__name__}: {exc}"[:500]
            self.ops.record_llm_call(**base, cache_hit=0, latency_ms=int((time.perf_counter() - t0) * 1000),
                                     ok=0, error=last_error)
            time.sleep(min(max(min(2 ** attempt, 8) * 0.25, retry_after), 30.0))  # honours Retry-After (e.g. Groq)
        self.last_error = last_error
        log(logger, logging.WARNING, "llm failed, using fallback", prompt=prompt.id, provider=self.provider_name,
            error=last_error)
        return LLMResult(fallback(), prompt.id, prompt.version, "fallback-after-error", False)

"""Typed configuration. Every value can be set with a KP_* environment variable or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KP_", env_file=".env", extra="ignore")

    state_dir: Path = Path(".kp_state")
    ops_db_url: str = ""  # empty -> sqlite file inside state_dir

    bus_backend: Literal["memory", "kafka"] = "memory"
    kafka_bootstrap: str = "localhost:9092"

    graph_backend: Literal["memory", "gremlin"] = "memory"
    gremlin_url: str = "ws://localhost:8182/gremlin"

    search_backend: Literal["memory", "opensearch"] = "memory"
    opensearch_url: str = "http://localhost:9200"

    # LLM: empty model -> deterministic offline provider (no network, used in CI).
    # The prefix picks the provider: "ollama/<model>" (local Ollama), "groq/<model>" (Groq), "openai/<model>" plus
    # KP_LLM_API_BASE (any OpenAI-compatible server: vLLM, LM Studio, llama.cpp, ...), "hf/<model-id>" (an open
    # model run in-process through transformers: pip install -e ".[local-llm]"), anything else -> LiteLLM.
    llm_model: str = ""
    llm_provider: Literal["auto", "ollama", "groq", "openai", "litellm", "transformers"] = "auto"  # when no prefix
    llm_api_base: str = ""  # Ollama: http://localhost:11434 (or $OLLAMA_HOST); Groq: https://api.groq.com/openai/v1
    llm_api_key: str = ""  # overrides GROQ_API_KEY / OPENAI_API_KEY for the chosen provider
    llm_json_mode: bool = True  # ask servers that support it for JSON-only output
    llm_timeout_s: float = 60.0  # raise for big local models on small machines
    llm_max_retries: int = 2
    llm_max_tokens: int = 800  # generation cap for in-process (hf/) models; smaller = faster on CPU
    llm_device: str = "cpu"  # in-process models: "cpu", "cuda", "cuda:0", "mps", ... (also the embedder default)

    # Embeddings follow the same rules (Groq serves none: use ollama/<model>, an OpenAI-compatible server, or
    # "hf/<model-id>" for sentence-transformers in-process: pip install -e ".[local-embeddings]").
    # "google/gemini-embedding-001" uses Google's Gemini embedding API with GOOGLE_API_KEY (or GEMINI_API_KEY).
    embed_model: str = ""
    embed_provider: Literal["auto", "ollama", "openai", "litellm", "transformers", "google"] = "auto"
    embed_api_base: str = ""
    embed_api_key: str = ""
    embed_device: str = ""  # device for hf/ embeddings; empty -> llm_device
    embed_dim: int = 0  # Google: output dimensionality (768, 1536 or 3072; 0 -> 768); other providers ignore it
    embed_task_type: str = "SEMANTIC_SIMILARITY"  # Google task type; RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY also valid

    auto_accept_threshold: float = 0.85  # >= this goes straight into the graph
    review_floor: float = 0.35  # below this nothing is proposed at all

    packs_dir: Path = Path("packs")
    api_keys_file: Path | None = None

    # the web application: accounts, sessions and secrets at rest
    app_name: str = "Knowledge Platform"
    secret_key: str = ""  # Fernet key for source credentials; empty -> generated once into <state_dir>/secret.key
    signup_open: bool = True  # anyone reaching the login page may create an account (first account is admin)
    session_days: int = 14
    cookie_secure: bool = False  # set true behind HTTPS

    def local_packs_dir(self) -> Path:
        """Packs drafted for a workspace from its own schema live here, next to the shared ``packs_dir``."""
        return self.state_dir / "packs"

    def ops_url(self) -> str:
        if self.ops_db_url:
            return self.ops_db_url
        self.state_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(self.state_dir / 'ops.db').resolve()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()

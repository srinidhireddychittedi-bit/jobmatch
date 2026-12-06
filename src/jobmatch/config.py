"""Application settings, read from environment variables (and a local .env file).

Docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/

Every setting has the prefix JOBMATCH_, e.g. JOBMATCH_LOG_LEVEL=DEBUG.
Real environment variables win over values in .env, so production never
depends on a file that might be left lying around.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JOBMATCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore unrelated keys in .env (e.g. POSTGRES_PASSWORD used by docker-compose).
        extra="ignore",
    )

    # "local" | "test" | "production": lets code make small environment-specific choices.
    environment: Literal["local", "test", "production"] = "local"

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Signs login tokens (JWT). Anyone with this value can act as any user, so in
    # production it must be set to a long random string (`openssl rand -hex 32`);
    # api/auth.py refuses to issue tokens without it. Local/test use a fixed dev value.
    jwt_secret: SecretStr = SecretStr("")
    token_ttl_minutes: int = 12 * 60

    # Browser origins allowed to call the API (the web UI). JSON list in the env var.
    cors_origins: list[str] = ["http://localhost:3000"]

    # SQLAlchemy URL using the psycopg (v3) driver. Used from Phase 1 onwards.
    database_url: str = Field(
        default="postgresql+psycopg://jobmatch:jobmatch@localhost:5432/jobmatch",
    )

    # --- LLM -------------------------------------------------------------------
    # "none" runs everything that doesn't strictly need an LLM (ingestion still
    # works; LLM extraction is skipped). See jobmatch/llm/factory.py.
    llm_provider: Literal["groq", "ollama", "none"] = "groq"
    # SecretStr: printed as '**********' in logs and reprs, so it can't leak by accident.
    groq_api_key: SecretStr | None = None
    # Groq model IDs: https://console.groq.com/docs/models
    # gpt-oss-20b supports strict JSON-schema structured outputs and is the
    # cheapest model that does, which suits high-volume extraction.
    extraction_model: str = "openai/gpt-oss-20b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    llm_timeout_seconds: float = 60.0
    # The Groq SDK retries 429/5xx itself, waiting as long as Retry-After says.
    # With a per-minute token limit, a few retries ride out the limit instead
    # of failing the call. (The first real run used the SDK default of 2.)
    llm_max_retries: int = 5
    # gpt-oss models "think" before answering, and that reasoning counts
    # against the output budget and the rate limit. Extraction is a factual
    # task, so "low" is enough. Set to "" to use the provider's default.
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = "low"

    # --- Embeddings ------------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Search ----------------------------------------------------------------
    # LLM for reading filters out of a typed query. Empty = extraction_model.
    query_model: str = ""
    # Cross-encoder for optional reranking (FastEmbed TextCrossEncoder name).
    # Empty disables reranking: requests asking for it get the normal order.
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Ingestion -------------------------------------------------------------
    # Jobs without an explicit expiry are expired this many days after posting.
    job_max_age_days: int = 60


@lru_cache
def get_settings() -> Settings:
    """Return the settings, built once per process.

    Wrapped in a function (rather than a module-level global) so tests can
    clear the cache with `get_settings.cache_clear()` after changing env vars.
    """
    return Settings()

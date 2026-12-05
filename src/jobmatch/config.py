"""Application settings, read from environment variables (and a local .env file).

Docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/

Every setting has the prefix JOBMATCH_, e.g. JOBMATCH_LOG_LEVEL=DEBUG.
Real environment variables win over values in .env, so production never
depends on a file that might be left lying around.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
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

    # SQLAlchemy URL using the psycopg (v3) driver. Used from Phase 1 onwards.
    database_url: str = Field(
        default="postgresql+psycopg://jobmatch:jobmatch@localhost:5432/jobmatch",
    )


@lru_cache
def get_settings() -> Settings:
    """Return the settings, built once per process.

    Wrapped in a function (rather than a module-level global) so tests can
    clear the cache with `get_settings.cache_clear()` after changing env vars.
    """
    return Settings()

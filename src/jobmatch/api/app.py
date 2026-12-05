"""FastAPI application factory.

Run locally with:  uv run uvicorn jobmatch.api.app:app --reload

`create_app()` builds a fresh app; tests call it directly so each test gets
a clean instance. The module-level `app` is what uvicorn imports.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from jobmatch import __version__
from jobmatch.api.middleware import request_id_middleware
from jobmatch.config import get_settings
from jobmatch.logging_config import configure_logging

logger = logging.getLogger("jobmatch")


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup and shutdown hooks.

    Docs: https://fastapi.tiangolo.com/advanced/events/ (lifespan replaces the
    deprecated @app.on_event). Code before `yield` runs at startup; code after
    it runs at shutdown. Database pools etc. will be opened here in later phases.
    """
    settings = get_settings()
    logger.info("app starting", extra={"environment": settings.environment})
    yield
    logger.info("app stopping")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="jobmatch", version=__version__, lifespan=lifespan)
    app.middleware("http")(request_id_middleware)

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        """Liveness check: the process is up and serving requests.

        Deliberately does not touch the database. A load balancer restarts
        the app when this fails, and restarting won't fix a database outage.
        A separate readiness check that includes the DB comes in Phase 1.
        """
        return HealthResponse(status="ok", version=__version__, environment=settings.environment)

    return app


app = create_app()

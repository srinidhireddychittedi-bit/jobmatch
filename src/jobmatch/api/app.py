"""FastAPI application factory.

Run locally with:  uv run uvicorn jobmatch.api.app:app --reload

`create_app()` builds a fresh app; tests call it directly so each test gets
a clean instance. The module-level `app` is what uvicorn imports.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from jobmatch import __version__
from jobmatch.api.agent import router as agent_router
from jobmatch.api.auth import router as auth_router
from jobmatch.api.deps import DbSession
from jobmatch.api.jobs import router as jobs_router
from jobmatch.api.middleware import request_id_middleware
from jobmatch.api.search import router as search_router
from jobmatch.api.users import router as users_router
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
    # Only the listed origins (the web UI) may call the API from a browser. Tokens travel
    # in the Authorization header, not cookies, so credentials are not allowed.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.include_router(auth_router)
    app.include_router(search_router)
    app.include_router(jobs_router)
    app.include_router(users_router)
    app.include_router(agent_router)

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        """Liveness check: the process is up and serving requests.

        Deliberately does not touch the database. A load balancer restarts
        the app when this fails, and restarting won't fix a database outage.
        The database is checked by /ready instead.
        """
        return HealthResponse(status="ok", version=__version__, environment=settings.environment)

    @app.get("/ready", tags=["ops"])
    def ready(db: DbSession) -> JSONResponse:
        """Readiness check: can this instance serve real traffic right now?

        Returns 503 if the database is unreachable, so a deploy platform keeps
        traffic away from this instance (or holds a rollout) until it recovers.
        """
        try:
            db.execute(text("SELECT 1"))
        except SQLAlchemyError:
            logger.exception("readiness check failed: database unreachable")
            return JSONResponse({"status": "unavailable", "database": "down"}, status_code=503)
        return JSONResponse({"status": "ready", "database": "up"})

    return app


app = create_app()

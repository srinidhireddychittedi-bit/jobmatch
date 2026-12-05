"""Tests for the /ready endpoint (readiness = database reachable)."""

from collections.abc import Iterator
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from jobmatch.api.app import create_app
from jobmatch.db.session import get_session


class BrokenSession:
    """Stands in for a Session whose database is down."""

    def execute(self, *args: Any, **kwargs: Any) -> None:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))


def test_ready_returns_503_when_database_is_down() -> None:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: BrokenSession()

    response = TestClient(app).get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "database": "down"}


def test_ready_returns_200_with_a_real_database(db: Session) -> None:
    def use_test_session() -> Iterator[Session]:
        yield db

    app = create_app()
    app.dependency_overrides[get_session] = use_test_session

    response = TestClient(app).get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "database": "up"}

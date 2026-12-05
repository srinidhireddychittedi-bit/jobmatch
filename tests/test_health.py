"""Tests for the /health endpoint and the request-ID middleware."""

from fastapi.testclient import TestClient

from jobmatch import __version__
from jobmatch.api.app import create_app


def make_client() -> TestClient:
    return TestClient(create_app())


def test_health_returns_ok() -> None:
    response = make_client().get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__


def test_response_has_generated_request_id() -> None:
    response = make_client().get("/health")

    # uuid4().hex is 32 hex characters.
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32


def test_safe_incoming_request_id_is_reused() -> None:
    response = make_client().get("/health", headers={"X-Request-ID": "abc-123"})

    assert response.headers["X-Request-ID"] == "abc-123"


def test_unsafe_incoming_request_id_is_replaced() -> None:
    # Spaces and other characters outside [A-Za-z0-9._-] are rejected,
    # so the client can't push arbitrary text into our logs.
    response = make_client().get("/health", headers={"X-Request-ID": "bad id; drop"})

    assert response.headers["X-Request-ID"] != "bad id; drop"
    assert len(response.headers["X-Request-ID"]) == 32

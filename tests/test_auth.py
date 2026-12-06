"""Sign-up, login and token checks, and that routes need a valid token."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from jobmatch.api import auth
from jobmatch.api.app import create_app
from jobmatch.config import get_settings
from jobmatch.db.models import User
from jobmatch.db.session import get_session
from tests.factories import make_user

CREDENTIALS = {"email": "Ada@Example.com", "password": "correct horse"}


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    def use_test_session() -> Iterator[Session]:
        yield db

    app = create_app()
    app.dependency_overrides[get_session] = use_test_session
    yield TestClient(app)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def login(client: TestClient, email: str, password: str) -> object:
    return client.post("/auth/login", data={"username": email, "password": password})


def test_signup_then_login_then_me(client: TestClient, db: Session) -> None:
    signup = client.post("/auth/signup", json=CREDENTIALS)
    assert signup.status_code == 201

    token = login(client, "ada@example.com", "correct horse").json()["access_token"]  # type: ignore[attr-defined]
    me = client.get("/auth/me", headers=bearer(token))
    assert me.status_code == 200 and me.json()["email"] == "Ada@example.com"  # domain is normalised
    # Only a hash is stored, never the password.
    stored = db.query(User).one().password_hash
    assert stored is not None and "correct horse" not in stored and stored.startswith("$argon2")


def test_duplicate_email_is_rejected_case_insensitively(client: TestClient) -> None:
    assert client.post("/auth/signup", json=CREDENTIALS).status_code == 201
    again = client.post("/auth/signup", json=CREDENTIALS | {"email": "ada@example.com"})
    assert again.status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {"email": "not-an-email", "password": "correct horse"},
        {"email": "a@example.com", "password": "short"},
        {"email": "a@example.com", "password": "x" * 129},
    ],
)
def test_signup_validates_input(client: TestClient, body: dict[str, str]) -> None:
    assert client.post("/auth/signup", json=body).status_code == 422


def test_wrong_password_and_unknown_user_look_the_same(client: TestClient) -> None:
    client.post("/auth/signup", json=CREDENTIALS)
    wrong = login(client, "ada@example.com", "wrong password")
    unknown = login(client, "nobody@example.com", "correct horse")
    assert wrong.status_code == unknown.status_code == 401  # type: ignore[attr-defined]
    assert wrong.json() == unknown.json()  # type: ignore[attr-defined]


def test_user_without_a_password_cannot_log_in(client: TestClient, db: Session) -> None:
    user = make_user(db)  # like an OAuth-only account: password_hash is NULL
    assert login(client, user.email, "anything at all").status_code == 401  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "path",
    ["/auth/me", "/me/profile", "/me/recommendations", "/me/memories", "/me/agent/sessions"],
)
def test_routes_need_a_token(client: TestClient, path: str) -> None:
    response = client.post(path) if path.endswith("sessions") else client.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_bad_tokens_are_rejected(client: TestClient, db: Session) -> None:
    user = make_user(db)
    secret = auth.DEV_SECRET
    now = datetime.now(UTC)

    def claims(**over: object) -> dict[str, object]:
        return {"sub": str(user.id), "exp": now + timedelta(minutes=5), **over}

    bad = {
        "expired": jwt.encode(claims(exp=now - timedelta(minutes=1)), secret, "HS256"),
        "wrong secret": jwt.encode(claims(), "another-secret-that-is-long-enough-xx", "HS256"),
        "unsigned (alg none)": jwt.encode(claims(), None, algorithm="none"),
        "no subject": jwt.encode({"exp": now + timedelta(minutes=5)}, secret, "HS256"),
        "subject not a number": jwt.encode(claims(sub="abc"), secret, "HS256"),
        "user no longer exists": jwt.encode(claims(sub="999999"), secret, "HS256"),
        "garbage": "not.a.token",
    }
    for name, token in bad.items():
        assert client.get("/auth/me", headers=bearer(token)).status_code == 401, name
    good = auth.create_token(user.id)
    assert client.get("/auth/me", headers=bearer(good)).status_code == 200


def test_production_refuses_to_sign_without_a_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBMATCH_ENVIRONMENT", "production")
    monkeypatch.setenv("JOBMATCH_JWT_SECRET", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="JWT_SECRET"):
            auth.create_token(1)
    finally:
        get_settings.cache_clear()


def test_cors_allows_only_the_web_ui_origin(client: TestClient) -> None:
    def preflight(origin: str) -> str | None:
        response = client.options(
            "/auth/login",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        return response.headers.get("access-control-allow-origin")

    assert preflight("http://localhost:3000") == "http://localhost:3000"
    assert preflight("https://evil.example") is None

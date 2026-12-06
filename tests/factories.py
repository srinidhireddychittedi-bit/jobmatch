"""Tiny helpers to create rows in tests with sensible defaults.

Plain functions instead of a factory library: each one is a few lines and
obvious to read. Override any column with keyword arguments.
"""

import hashlib
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from jobmatch.api.auth import create_token
from jobmatch.db.models import Company, Job, Skill, Source, User
from jobmatch.ingest.connectors.base import RawJob

# A fixed "now" makes time-based queries deterministic.
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

_counter = 0


def _next() -> int:
    global _counter
    _counter += 1
    return _counter


def make_source(db: Session, **overrides: Any) -> Source:
    n = _next()
    source = Source(name=f"source-{n}", base_url=f"https://source{n}.example", **overrides)
    db.add(source)
    db.flush()  # flush (not commit) so the row gets an id inside the test transaction
    return source


def make_company(db: Session, name: str = "Acme", **overrides: Any) -> Company:
    company = Company(name=name, normalized_name=f"{name.lower()}-{_next()}", **overrides)
    db.add(company)
    db.flush()
    return company


def make_job(db: Session, source: Source, **overrides: Any) -> Job:
    n = _next()
    values: dict[str, Any] = {
        "source_id": source.id,
        "external_id": f"ext-{n}",
        "title": f"Job {n}",
        "description": "A job.",
        "url": f"https://jobs.example/{n}",
        "posted_at": NOW,
        "content_hash": hashlib.sha256(str(n).encode()).hexdigest(),
    }
    values.update(overrides)
    job = Job(**values)
    db.add(job)
    db.flush()
    return job


def make_skill(db: Session, name: str, aliases: list[str] | None = None) -> Skill:
    skill = Skill(name=name, aliases=aliases or [])
    db.add(skill)
    db.flush()
    return skill


def make_user(db: Session, email: str | None = None) -> User:
    user = User(email=email or f"user{_next()}@example.com")
    db.add(user)
    db.flush()
    return user


def sign_in(client: TestClient, user: User) -> User:
    """Make every later request from `client` come from `user` (sends their token)."""
    client.headers["Authorization"] = f"Bearer {create_token(user.id)}"
    return user


def make_raw(**overrides: object) -> RawJob:
    values: dict[str, object] = {
        "external_id": str(_next()),
        "title": "Backend Engineer",
        "company_name": "Acme",
        "description_html": "<p>Python and SQL.</p>",
        "url": "https://jobs.example/1",
        "posted_at": NOW,
    }
    values.update(overrides)
    return RawJob(**values)  # type: ignore[arg-type]

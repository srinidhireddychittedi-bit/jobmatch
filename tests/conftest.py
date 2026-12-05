"""Shared pytest fixtures, mainly for tests that need a real Postgres.

Database tests run against a throwaway database named in
JOBMATCH_TEST_DATABASE_URL (its name must end in "_test"; it is dropped and
recreated on every run). Locally, start it with `docker compose up -d db`.

  - Not set locally  -> database tests are skipped, with a clear reason.
  - Not set in CI    -> the run fails, so CI can never go green by skipping them.

Isolation: each test runs inside a transaction that is rolled back at the
end, so tests never see each other's rows and need no cleanup code.
Docs for this pattern: https://docs.sqlalchemy.org/en/20/orm/session_transaction.html#joining-a-session-into-an-external-transaction-such-as-for-test-suites
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.orm import Session

from jobmatch.db.session import make_engine

REPO_ROOT = Path(__file__).resolve().parents[1]


def alembic_config(database_url: str) -> Config:
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url)
    return config


@pytest.fixture(scope="session")
def test_database_url() -> str:
    url = os.environ.get("JOBMATCH_TEST_DATABASE_URL")
    if not url:
        if os.environ.get("CI"):
            pytest.fail("JOBMATCH_TEST_DATABASE_URL must be set in CI")
        pytest.skip("JOBMATCH_TEST_DATABASE_URL not set; skipping database tests")

    db_name = make_url(url).database or ""
    if not db_name.endswith("_test"):
        # Guard against pointing the tests at a real database and dropping it.
        pytest.fail(f"test database name must end in '_test', got {db_name!r}")
    return url


@pytest.fixture(scope="session")
def engine(test_database_url: str) -> Iterator[Engine]:
    """Create a fresh test database and migrate it to the latest schema."""
    url = make_url(test_database_url)
    # Connect to the server's default "postgres" database to drop/create ours.
    # AUTOCOMMIT because CREATE/DROP DATABASE can't run inside a transaction.
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()

    # Build the schema with the real migrations, not Base.metadata.create_all(),
    # so the tests also prove the migrations work.
    command.upgrade(alembic_config(test_database_url), "head")

    engine = make_engine(test_database_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine: Engine) -> Iterator[Session]:
    """A session whose changes are all rolled back after the test."""
    with engine.connect() as connection:
        outer = connection.begin()
        # "create_savepoint": session.commit() inside a test only releases a
        # savepoint, so the outer transaction can still roll everything back.
        session = Session(bind=connection, join_transaction_mode="create_savepoint")
        try:
            yield session
        finally:
            session.close()
            outer.rollback()

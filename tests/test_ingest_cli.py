"""Regression tests for problems found in the first real ingestion run (2026-12-05)."""

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import jobmatch.ingest.__main__ as cli
from jobmatch.db.models import IngestRun
from jobmatch.ingest.sync import SyncDeps, SyncOptions, backfill_extractions, sync_source
from jobmatch.llm.groq_client import GroqClient
from tests.factories import make_raw
from tests.fakes import FakeConnector, FakeEmbedder, FakeLLM, extraction_json


def test_sync_command_exit_code_after_session_closes(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real run crashed computing the exit code: it read IngestRun objects
    # after the session had closed (DetachedInstanceError).
    monkeypatch.setattr(cli, "Session", lambda engine: db)  # main() closes it, like production
    monkeypatch.setattr(cli, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "all_connectors", lambda: [FakeConnector(jobs=[make_raw()])])
    monkeypatch.setattr(cli, "make_embedder", lambda settings: FakeEmbedder())

    assert cli.main(["sync", "--no-llm"]) == 0


def test_backfill_extracts_queued_jobs_without_fetching(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw(description_html=f"<p>{i}</p>") for i in range(3)])
    deps = SyncDeps(http=None, llm=None, embedder=FakeEmbedder())  # type: ignore[arg-type]
    sync_source(db, source, deps, SyncOptions(force=True))  # no LLM: 3 jobs queued
    runs_before = db.scalar(select(func.count()).select_from(IngestRun))

    totals = backfill_extractions(db, FakeLLM(default=extraction_json()), max_per_source=10)

    assert (totals.extracted, totals.failed) == (3, 0)
    assert source.fetch_count == 1  # the backfill didn't call the source
    assert db.scalar(select(func.count()).select_from(IngestRun)) == runs_before  # no fake "sync"


def test_groq_client_sends_reasoning_effort_and_strict_schema() -> None:
    sent: dict[str, Any] = {}

    def create(**kwargs: Any) -> Any:
        sent.update(kwargs)
        message = SimpleNamespace(content="{}")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
            model="m",
        )

    client = GroqClient(api_key="test", model="m", reasoning_effort="low")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )  # type: ignore[assignment]

    client.complete([{"role": "user", "content": "hi"}], json_schema={"type": "object"})

    assert sent["reasoning_effort"] == "low"
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert sent["temperature"] == 0

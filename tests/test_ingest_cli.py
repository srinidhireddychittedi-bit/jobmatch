"""Regression tests for problems found in the first real ingestion run (2026-12-05)."""

import json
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


def _bad_request(body: dict[str, Any]) -> Any:
    import groq
    import httpx

    response = httpx.Response(400, request=httpx.Request("POST", "https://x"))
    return groq.BadRequestError("bad", response=response, body=body)


def _client_raising(exc: Exception) -> GroqClient:
    def create(**_: Any) -> Any:
        raise exc

    client = GroqClient(api_key="test", model="m")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )  # type: ignore[assignment]
    return client


RESPOND_TOOL = [{"type": "function", "function": {"name": "respond"}}]


def test_groq_client_salvages_a_tool_name_with_a_channel_tag() -> None:
    body = {
        "error": {
            "code": "tool_use_failed",
            "failed_generation": '{"name": "respond<|channel|>commentary", '
            '"arguments": {"message": "hi", "job_ids": [1]}}',
        }
    }
    turn = _client_raising(_bad_request(body)).chat([], RESPOND_TOOL)
    assert [c.name for c in turn.tool_calls] == ["respond"]
    assert json.loads(turn.tool_calls[0].arguments) == {"message": "hi", "job_ids": [1]}


def test_groq_client_does_not_salvage_unknown_tools_or_other_errors() -> None:
    import pytest

    from jobmatch.llm.base import LLMError

    unknown = {
        "error": {
            "code": "tool_use_failed",
            "failed_generation": '{"name": "delete_everything", "arguments": {}}',
        }
    }
    other = {"error": {"code": "invalid_request_error"}}
    for body in (unknown, other):
        with pytest.raises(LLMError):
            _client_raising(_bad_request(body)).chat([], RESPOND_TOOL)

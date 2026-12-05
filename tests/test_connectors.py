"""Connector tests: recorded responses served by httpx.MockTransport (no network).

MockTransport docs: https://www.python-httpx.org/advanced/transports/#mock-transports
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from jobmatch.ingest.connectors.arbeitnow import ArbeitnowConnector
from jobmatch.ingest.connectors.base import annualize, map_employment_type
from jobmatch.ingest.connectors.jobicy import JobicyConnector
from jobmatch.ingest.connectors.remotive import RemotiveConnector

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def client_returning(routes: dict[str, Any]) -> tuple[httpx.Client, list[httpx.Request]]:
    """A client whose requests are answered from `routes` ({"path?query": json}).
    Also returns the list of requests made, so tests can check what was called."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        key = request.url.path + ("?" + request.url.query.decode() if request.url.query else "")
        return httpx.Response(200, json=routes[key])

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def no_sleep(_: float) -> None:
    pass


def test_remotive_parses_jobs() -> None:
    client, _ = client_returning({"/api/remote-jobs": load("remotive.json")})

    result = RemotiveConnector().fetch(client)

    assert result.complete
    first, second = result.jobs
    assert first.external_id == "1000001"
    assert first.title == "Senior Python Engineer"  # trailing space stripped
    assert first.company_name == "Example Analytics Inc."
    assert first.posted_at == datetime(2026, 12, 2, 20, 2, 27, tzinfo=UTC)
    assert first.remote_type == "remote"
    assert first.employment_type == "full_time"
    assert first.salary_text == "$85k - $155k"  # left for the LLM to parse
    assert first.salary_min is None
    assert first.location == "Europe, EMEA"
    assert second.employment_type == "contract"  # freelance -> contract
    assert second.salary_text is None  # "" -> None


def test_arbeitnow_follows_pages_until_last() -> None:
    client, seen = client_returning(
        {
            "/api/job-board-api?page=1": load("arbeitnow_page1.json"),
            "/api/job-board-api?page=2": load("arbeitnow_page2.json"),
        }
    )

    result = ArbeitnowConnector(sleep=no_sleep).fetch(client)

    assert len(seen) == 2
    assert result.complete  # page 2 had no "next" link
    berlin, munich = result.jobs
    assert berlin.external_id == "backend-developer-berlin-100001"
    assert berlin.remote_type is None  # remote=false doesn't say onsite vs hybrid
    assert berlin.employment_type == "full_time"
    assert berlin.seniority == "mid"  # from job_types ["Full Time", "Mid"]
    assert munich.remote_type == "remote"
    assert munich.employment_type == "part_time"  # "student" -> part time


def test_arbeitnow_page_cap_marks_listing_incomplete() -> None:
    client, seen = client_returning({"/api/job-board-api?page=1": load("arbeitnow_page1.json")})

    result = ArbeitnowConnector(max_pages=1, sleep=no_sleep).fetch(client)

    assert len(seen) == 1
    assert not result.complete  # there was a next page we didn't load


def test_jobicy_parses_structured_salary_and_level() -> None:
    client, _ = client_returning({"/api/jobs?count=100": load("jobicy.json")})

    result = JobicyConnector(sleep=no_sleep).fetch(client)

    assert result.complete
    junior, vp = result.jobs
    assert junior.seniority == "junior"  # "Entry-Level, Junior"
    assert junior.salary_min is None  # no salary keys in the posting
    assert junior.expires_at == datetime(2027, 1, 4, 23, 59, 59, tzinfo=UTC)
    assert vp.seniority == "lead"  # Director -> lead
    assert vp.employment_type == "contract"
    assert (vp.salary_min, vp.salary_max, vp.currency) == (300_000, 360_000, "USD")  # monthly x12


def test_map_employment_type() -> None:
    assert map_employment_type(["Full-Time (English)"]) == "full_time"
    assert map_employment_type(["Internship", "Full time"]) == "internship"  # first rule wins
    assert map_employment_type(["Befristeter Vertrag"]) == "temporary"
    assert map_employment_type(["Something else"]) is None


def test_annualize() -> None:
    assert annualize(5000, "monthly") == 60_000
    assert annualize(20, "hourly") == 41_600
    assert annualize(100_000, None) == 100_000  # assume yearly
    assert annualize(300, "daily") == 78_000
    assert annualize(1, "per fortnight") is None  # unknown period
    assert annualize(None, "yearly") is None

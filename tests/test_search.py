"""Search against a real Postgres + pgvector: retrievers, filters, logging, the endpoint.

Embeddings come from FakeEmbedder. To make "semantically similar" testable
without a real model, chosen texts are pinned to chosen vectors: any text
containing "Server-side" and the query "backend" get nearly the same vector.
"""

from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.api.app import create_app
from jobmatch.api.deps import get_search_services
from jobmatch.db.models import Job, JobEmbedding, QueryLog, Source
from jobmatch.db.session import get_session
from jobmatch.search.filters import SearchFilters, filter_conditions
from jobmatch.search.retrieval import fulltext_ids, vector_ids
from jobmatch.search.service import SearchRequest, SearchServices, search
from tests.factories import NOW, make_company, make_job, make_source
from tests.fakes import FakeEmbedder, unit_vector
from tests.test_search_units import FakeReranker

DIM = 384


def make_embedder() -> FakeEmbedder:
    # Pins are case-sensitive substrings. The query "backend" and any job text
    # containing "Server-side" get nearly the same vector; "Frontend" is far away.
    # ("Backend Tester" doesn't contain lower-case "backend", so it gets a random vector.)
    return FakeEmbedder(
        pinned={
            "backend": unit_vector(DIM, 0),
            "Server-side": unit_vector(DIM, 0, wobble=0.1),
            "Frontend": unit_vector(DIM, 50),
        }
    )


def add_job(db: Session, source: Source, embedder: FakeEmbedder, **values: Any) -> Job:
    job = make_job(db, source, **values)
    vector = embedder.embed_documents([f"{job.title}\n{job.description}"])[0]
    db.add(
        JobEmbedding(
            job_id=job.id,
            model_name=embedder.model_name,
            embedding=vector,
            content_hash=job.content_hash,
        )
    )
    db.flush()
    return job


def all_conditions(**filters: Any) -> list[Any]:
    return filter_conditions(SearchFilters(**filters), NOW)


# --- Retrievers ----------------------------------------------------------------------


def test_fulltext_ranks_title_matches_first_and_stems_words(db: Session) -> None:
    source = make_source(db)
    body = make_job(db, source, title="Data Analyst", description="Some engineering work")
    title = make_job(db, source, title="Platform Engineer", description="Kubernetes")
    make_job(db, source, title="Chef", description="Cooking")

    # "engineers" is stemmed to "engin", the same as "Engineer" and "engineering".
    ids = fulltext_ids(db, "engineers", all_conditions(), limit=10)

    assert ids == [title.id, body.id]


def test_vector_search_finds_meaning_without_shared_words(db: Session) -> None:
    source = make_source(db)
    embedder = make_embedder()
    semantic = add_job(db, source, embedder, title="Server-side developer", description="APIs")
    add_job(db, source, embedder, title="Frontend developer", description="CSS")

    query_vector = embedder.embed_query("backend")
    ids = vector_ids(db, query_vector, embedder.model_name, all_conditions(), limit=1)

    assert ids == [semantic.id]
    # Full-text can't find it: no job contains the word "backend".
    assert fulltext_ids(db, "backend", all_conditions(), limit=10) == []


def test_filters_are_applied_inside_retrieval_not_after(db: Session) -> None:
    # 10 onsite jobs are closer to the query than the single remote one. If
    # filtering happened after taking the top 5, the remote job would be lost.
    source = make_source(db)
    embedder = make_embedder()
    for _ in range(10):
        add_job(db, source, embedder, title="Backend", remote_type="onsite")
    remote = add_job(db, source, embedder, title="Server-side", remote_type="remote")

    query_vector = embedder.embed_query("backend")
    ids = vector_ids(
        db, query_vector, embedder.model_name, all_conditions(remote_types=["remote"]), limit=5
    )

    assert ids == [remote.id]


# --- Filters -----------------------------------------------------------------------


def matching_ids(db: Session, **filters: Any) -> set[int]:
    return set(db.scalars(select(Job.id).where(*all_conditions(**filters))))


def test_expired_and_duplicate_jobs_are_never_returned(db: Session) -> None:
    source = make_source(db)
    live = make_job(db, source)
    make_job(db, source, status="expired")
    make_job(db, source, duplicate_of_id=live.id)

    # Each test runs in its own rolled-back transaction, so these are the only jobs.
    assert matching_ids(db) == {live.id}


def test_each_filter(db: Session) -> None:
    source = make_source(db)
    munich = make_job(db, source, location="Munich, Bavaria", remote_type="hybrid")
    usa = make_job(db, source, location="USA", remote_type="remote", seniority="senior")
    anywhere = make_job(db, source, location="Worldwide", remote_type="remote")
    old = make_job(db, source, location="Paris", posted_at=NOW - timedelta(days=40))
    rich = make_job(db, source, salary_min=90000, salary_max=120000, employment_type="contract")
    poor = make_job(db, source, salary_min=30000, salary_max=40000)
    only_min = make_job(db, source, salary_min=70000)
    created = {munich.id, usa.id, anywhere.id, old.id, rich.id, poor.id, only_min.id}

    def found(**filters: Any) -> set[int]:
        return matching_ids(db, **filters)

    assert found(locations=["Europe"]) == {munich.id, anywhere.id, old.id}
    assert found(locations=["Germany"]) == {munich.id, anywhere.id}
    assert found(remote_types=["remote"]) == {usa.id, anywhere.id}
    assert found(seniorities=["senior"]) == {usa.id}
    assert found(employment_types=["contract"]) == {rich.id}
    assert found(posted_within_days=30) == created - {old.id}
    # Salary: the top of the range counts; unknown salaries stay in by default.
    assert found(salary_floor=60000) == created - {poor.id}
    assert found(salary_floor=60000, include_unknown_salary=False) == {rich.id, only_min.id}


def test_location_filter_value_is_a_bound_parameter(db: Session) -> None:
    source = make_source(db)
    make_job(db, source, location="Berlin")
    # SQL and regex metacharacters in user input are matched literally, never executed.
    assert matching_ids(db, locations=["Berlin') OR 1=1 --"]) == set()
    assert matching_ids(db, locations=[".*"]) == set()
    assert len(matching_ids(db, locations=["berlin"])) == 1


# --- The full pipeline ---------------------------------------------------------------


@pytest.fixture
def services() -> SearchServices:
    return SearchServices(embedder=make_embedder(), llm=None, reranker=FakeReranker())


@pytest.fixture
def jobs(db: Session, services: SearchServices) -> dict[str, Job]:
    source = make_source(db, attribution="Jobs from Source")
    company = make_company(db, "Acme")
    embedder = services.embedder
    assert isinstance(embedder, FakeEmbedder)
    return {
        "both": add_job(
            db, source, embedder, title="Backend Engineer", description="Server-side Python",
            remote_type="remote", company_id=company.id,
        ),
        "words": add_job(
            db, source, embedder, title="Backend Tester", description="Manual QA",
            remote_type="onsite",
        ),
        "meaning": add_job(
            db, source, embedder, title="Server-side Developer", description="Go APIs",
            remote_type="remote",
        ),
        "other": add_job(
            db, source, embedder, title="Frontend Developer", description="React",
            remote_type="remote",
        ),
    }  # fmt: skip


def run(db: Session, services: SearchServices, **request: Any) -> Any:
    return search(db, SearchRequest(**request), services, now=NOW)


def test_hybrid_combines_both_retrievers(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    response = run(db, services, query="backend", understand=False)
    ids = [r.id for r in response.results]

    # Found by both lists -> first. Then the word-only and meaning-only matches.
    assert ids[0] == jobs["both"].id
    assert {jobs["words"].id, jobs["meaning"].id} <= set(ids)
    top = response.results[0]
    assert top.scores.fulltext_rank == 1 and top.scores.vector_rank is not None
    assert top.company == "Acme" and top.attribution == "Jobs from Source"


def test_modes_use_one_retriever_each(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    fulltext = run(db, services, query="backend", mode="fulltext", understand=False)
    vector = run(db, services, query="backend", mode="vector", understand=False, limit=2)

    assert jobs["meaning"].id not in [r.id for r in fulltext.results]
    assert all(r.scores.vector_rank is None for r in fulltext.results)
    assert {r.id for r in vector.results} == {jobs["both"].id, jobs["meaning"].id}


def test_parsed_filters_apply_and_every_query_is_logged(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    response = run(db, services, query="remote backend jobs")

    assert response.parsed_by == "rules"
    assert response.search_text == "backend"
    assert response.filters.remote_types == ["remote"]
    assert jobs["words"].id not in [r.id for r in response.results]  # it's onsite

    entry = db.get(QueryLog, response.query_id)
    assert entry is not None
    assert entry.query == "remote backend jobs"
    assert entry.mode == "hybrid"
    assert entry.result_ids == [r.id for r in response.results]
    assert entry.filters["applied"] == {"remote_types": ["remote"]}
    assert entry.filters["search_text"] == "backend"
    assert entry.latency_ms is not None


def test_explicit_filters_win_over_parsed_ones(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    response = run(db, services, query="remote backend", filters={"remote_types": ["onsite"]})
    assert [r.id for r in response.results] == [jobs["words"].id]


def test_filter_only_query_browses_newest(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    response = run(db, services, query="remote jobs")
    assert response.mode == "browse"
    assert response.search_text == ""
    assert jobs["words"].id not in [r.id for r in response.results]


def test_rerank_reorders_and_is_reported(
    db: Session, services: SearchServices, jobs: dict[str, Job]
) -> None:
    # FakeReranker scores by how often the query's first word appears.
    response = run(db, services, query="Server-side", understand=False, rerank=True)

    assert response.mode == "hybrid_rerank"
    assert response.results[0].scores.rerank is not None
    scores = [r.scores.rerank for r in response.results]
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]


def test_rerank_without_a_reranker_is_skipped(db: Session, jobs: dict[str, Job]) -> None:
    services = SearchServices(embedder=make_embedder(), llm=None, reranker=None)
    response = run(db, services, query="backend", understand=False, rerank=True)
    assert response.mode == "hybrid"


# --- The HTTP endpoint ---------------------------------------------------------------


@pytest.fixture
def client(db: Session, services: SearchServices) -> TestClient:
    def use_test_session() -> Iterator[Session]:
        yield db

    app = create_app()
    app.dependency_overrides[get_session] = use_test_session
    app.dependency_overrides[get_search_services] = lambda: services
    return TestClient(app)


def test_search_endpoint(client: TestClient, jobs: dict[str, Job]) -> None:
    response = client.post("/search", json={"query": "remote backend", "limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["filters"]["remote_types"] == ["remote"]
    assert body["results"][0]["id"] == jobs["both"].id
    assert body["results"][0]["url"].startswith("https://")
    assert body["results"][0]["source"]


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "x" * 501},
        {"query": "python", "limit": 500},
        {"query": "python", "mode": "magic"},
        {"query": "python", "filters": {"remote_types": ["moon"]}},
        {"query": "python", "filters": {"unknown": 1}},
    ],
)
def test_search_endpoint_rejects_bad_input(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post("/search", json=payload).status_code == 422

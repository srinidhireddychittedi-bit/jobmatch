"""End-to-end tests of the sync job against real Postgres, with fake sources,
a fake LLM and a fake embedder. Each test checks one guarantee from the spec."""

from datetime import datetime, timedelta

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jobmatch.db.models import Company, ExtractionCache, Job, JobEmbedding, JobSkill, Skill
from jobmatch.ingest.skills import sync_vocabulary
from jobmatch.ingest.sync import SyncDeps, SyncOptions, sync_all, sync_source
from tests.factories import NOW, make_raw
from tests.fakes import FakeConnector, FakeEmbedder, FakeLLM, extraction_json, unit_vector


@pytest.fixture
def vocab(db: Session) -> None:
    sync_vocabulary(db)


class Clock:
    """A controllable 'now' so interval and expiry logic is deterministic."""

    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


def make_deps(
    llm: FakeLLM | None = None, embedder: FakeEmbedder | None = None, clock: Clock | None = None
) -> SyncDeps:
    return SyncDeps(
        http=httpx.Client(),  # never used: fake connectors don't make requests
        llm=llm,
        embedder=embedder or FakeEmbedder(),
        now=clock or Clock(),
    )


FORCE = SyncOptions(force=True)


def all_jobs(db: Session) -> dict[str, Job]:
    db.expire_all()
    return {job.external_id: job for job in db.scalars(select(Job))}


def skills_of(db: Session, job: Job) -> dict[str, bool]:
    rows = db.execute(
        select(Skill.name, JobSkill.required).join(JobSkill).where(JobSkill.job_id == job.id)
    )
    return {name: required for name, required in rows}


# --- First sync -------------------------------------------------------------------------


def test_first_sync_stores_extracts_and_embeds(db: Session, vocab: None) -> None:
    source = FakeConnector(
        jobs=[
            make_raw(external_id="a", title="Senior Python Developer", tags=["docker"]),
            make_raw(external_id="b", title="Designer", company_name="Acme, Inc."),
        ]
    )
    llm = FakeLLM(
        default=extraction_json(required_skills=["Python", "Postgres"], remote_type="remote")
    )

    run = sync_source(db, source, make_deps(llm), FORCE)

    assert (run.status, run.fetched, run.new, run.extracted, run.embedded) == (
        "succeeded",
        2,
        2,
        2,
        2,
    )
    assert run.input_tokens == 200 and float(run.cost_usd) == 0.0  # fake model has no price
    jobs = all_jobs(db)
    a = jobs["a"]
    assert a.seniority == "senior"  # from the title rule (the LLM said nothing)
    assert a.remote_type == "remote"  # from the LLM
    assert a.extraction_hash == a.content_hash
    # "Postgres" was normalised via aliases; the tag "docker" is optional.
    assert skills_of(db, a) == {"python": True, "postgresql": True, "docker": False}
    # "Acme" and "Acme, Inc." are one company.
    assert db.scalar(select(func.count()).select_from(Company)) == 1
    assert db.scalar(select(func.count()).select_from(JobEmbedding)) == 2


def test_second_identical_sync_does_no_work(db: Session, vocab: None) -> None:
    source = FakeConnector(jobs=[make_raw(external_id="a"), make_raw(external_id="b")])
    llm = FakeLLM(default=extraction_json())
    embedder = FakeEmbedder()
    deps = make_deps(llm, embedder)
    sync_source(db, source, deps, FORCE)
    llm_calls, embed_calls = len(llm.calls), len(embedder.calls)

    run = sync_source(db, source, deps, FORCE)

    assert (run.new, run.updated, run.unchanged) == (0, 0, 2)
    assert (run.extracted, run.embedded) == (0, 0)
    assert len(llm.calls) == llm_calls  # no LLM cost
    assert len(embedder.calls) == embed_calls  # no embedding work


def test_changed_job_is_reprocessed_alone(db: Session, vocab: None) -> None:
    a, b = make_raw(external_id="a"), make_raw(external_id="b")
    source = FakeConnector(jobs=[a, b])
    llm = FakeLLM(default=extraction_json())
    embedder = FakeEmbedder()
    deps = make_deps(llm, embedder)
    sync_source(db, source, deps, FORCE)

    source.jobs = [a, make_raw(external_id="b", description_html="<p>Now with Rust.</p>")]
    run = sync_source(db, source, deps, FORCE)

    assert (run.new, run.updated, run.unchanged) == (0, 1, 1)
    assert (run.extracted, run.embedded) == (1, 1)
    assert "Now with Rust." in embedder.calls[-1][0]


def test_extraction_cache_prevents_paying_twice(db: Session, vocab: None) -> None:
    # The same posting text on two different sources: one LLM call, one cache hit.
    llm = FakeLLM(default=extraction_json(required_skills=["go"]))
    deps = make_deps(llm)
    first = FakeConnector("first", [make_raw(external_id="x", url="https://one.example/x")])
    second = FakeConnector("second", [make_raw(external_id="y", url="https://two.example/y")])

    sync_source(db, first, deps, FORCE)
    run = sync_source(db, second, deps, FORCE)

    assert len(llm.calls) == 1
    assert run.extraction_cache_hits == 1 and run.extracted == 0
    assert db.scalar(select(func.count()).select_from(ExtractionCache)) == 1
    assert skills_of(db, all_jobs(db)["y"]) == {"go": True}


# --- Expiry -------------------------------------------------------------------------------


def test_job_missing_from_complete_listing_is_expired(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw(external_id=x) for x in "abc"])
    deps = make_deps()
    sync_source(db, source, deps, FORCE)

    source.jobs = source.jobs[:2]  # "c" was taken down
    run = sync_source(db, source, deps, FORCE)

    assert run.expired == 1
    assert all_jobs(db)["c"].status == "expired"


def test_missing_job_kept_when_listing_incomplete(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw(external_id=x) for x in "abc"])
    deps = make_deps()
    sync_source(db, source, deps, FORCE)

    source.jobs, source.complete = source.jobs[:2], False  # page cap hit
    run = sync_source(db, source, deps, FORCE)

    assert run.expired == 0
    assert all_jobs(db)["c"].status == "active"


def test_suspiciously_small_fetch_expires_nothing(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw(external_id=str(i)) for i in range(10)])
    deps = make_deps()
    sync_source(db, source, deps, FORCE)

    source.jobs = source.jobs[:2]  # 2 of 10: more likely a broken API than 8 removals
    run = sync_source(db, source, deps, FORCE)

    assert run.expired == 0


def test_reappearing_job_is_reactivated(db: Session) -> None:
    job = make_raw(external_id="a")
    source = FakeConnector(jobs=[job, make_raw(external_id="b")])
    deps = make_deps()
    sync_source(db, source, deps, FORCE)
    source.jobs = [source.jobs[1]]
    sync_source(db, source, deps, SyncOptions(force=True, expire_guard_ratio=0))

    source.jobs = [job, source.jobs[0]]
    sync_source(db, source, deps, FORCE)

    assert all_jobs(db)["a"].status == "active"


def test_stale_jobs_expire_by_date(db: Session) -> None:
    source = FakeConnector(
        jobs=[
            make_raw(external_id="past", expires_at=NOW - timedelta(days=1)),
            make_raw(external_id="old", posted_at=NOW - timedelta(days=90)),
            make_raw(external_id="fresh"),
        ]
    )

    report = sync_all(db, [source], make_deps(), FORCE)

    assert report.stale_expired == 2
    statuses = {k: v.status for k, v in all_jobs(db).items()}
    assert statuses == {"past": "expired", "old": "expired", "fresh": "active"}


# --- Failures and limits ---------------------------------------------------------------------


def test_fetch_failure_expires_nothing(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw(external_id="a")])
    deps = make_deps()
    sync_source(db, source, deps, FORCE)

    source.error = "HTTP 503"
    run = sync_source(db, source, deps, FORCE)

    assert run.status == "failed" and "503" in (run.error or "")
    assert all_jobs(db)["a"].status == "active"


def test_one_bad_job_does_not_fail_the_sync(db: Session) -> None:
    bad = make_raw(external_id="bad", remote_type="sometimes")  # violates a CHECK constraint
    source = FakeConnector(jobs=[make_raw(external_id="ok1"), bad, make_raw(external_id="ok2")])

    run = sync_source(db, source, make_deps(), FORCE)

    assert (run.status, run.new, run.failed) == ("succeeded", 2, 1)
    assert set(all_jobs(db)) == {"ok1", "ok2"}


def test_extraction_failure_keeps_the_job_and_retries_next_run(db: Session) -> None:
    llm = FakeLLM(["garbage", "still garbage"], default=extraction_json(seniority="junior"))
    source = FakeConnector(jobs=[make_raw(external_id="a")])
    deps = make_deps(llm)

    first = sync_source(db, source, deps, FORCE)
    assert (first.failed, first.extracted) == (1, 0)
    assert all_jobs(db)["a"].extraction_hash is None  # still pending

    second = sync_source(db, source, deps, FORCE)
    assert second.extracted == 1
    assert all_jobs(db)["a"].seniority == "junior"


def test_without_llm_jobs_still_get_rules_and_tag_skills(db: Session, vocab: None) -> None:
    source = FakeConnector(jobs=[make_raw(external_id="a", title="Junior Dev", tags=["Python"])])

    run = sync_source(db, source, make_deps(llm=None), FORCE)

    job = all_jobs(db)["a"]
    assert run.extracted == 0
    assert job.seniority == "junior"
    assert skills_of(db, job) == {"python": False}


def test_min_interval_is_respected(db: Session) -> None:
    source = FakeConnector(jobs=[make_raw()])  # minimum interval: 6 hours
    clock = Clock()
    deps = make_deps(clock=clock)
    sync_source(db, source, deps, SyncOptions())

    clock.now += timedelta(hours=1)
    skipped = sync_source(db, source, deps, SyncOptions())
    clock.now += timedelta(hours=6)
    ran = sync_source(db, source, deps, SyncOptions())

    assert skipped.status == "skipped"
    assert ran.status == "succeeded"
    assert source.fetch_count == 2


def test_extraction_cap_limits_llm_calls(db: Session) -> None:
    llm = FakeLLM(default=extraction_json())
    # Different text per job, so the extraction cache can't serve any of them.
    source = FakeConnector(
        jobs=[make_raw(external_id=str(i), description_html=f"<p>Job {i}</p>") for i in range(5)]
    )

    run = sync_source(
        db, source, make_deps(llm), SyncOptions(force=True, max_extractions_per_source=2)
    )

    assert run.extracted == 2 and len(llm.calls) == 2


# --- Deduplication -------------------------------------------------------------------------------


def test_same_job_on_two_sources_is_marked_duplicate(db: Session) -> None:
    deps = make_deps()
    board_a = FakeConnector(
        "a", [make_raw(external_id="1", title="Sr. Data Engineer", location="Berlin")]
    )
    board_b = FakeConnector(
        "b", [make_raw(external_id="2", title="Senior Data Engineer (m/w/d)", location="berlin")]
    )

    sync_source(db, board_a, deps, FORCE)
    run = sync_source(db, board_b, deps, FORCE)

    jobs = all_jobs(db)
    assert run.duplicates == 1
    assert jobs["2"].duplicate_of_id == jobs["1"].id
    assert jobs["1"].duplicate_of_id is None


def test_similar_embeddings_catch_reworded_titles(db: Session) -> None:
    embedder = FakeEmbedder(
        pinned={
            "Python Data Engineer": unit_vector(384, 0),
            "Data Engineer (Python)": unit_vector(384, 0, wobble=0.05),  # cosine ~0.999
        }
    )
    deps = make_deps(embedder=embedder)
    first = make_raw(external_id="1", title="Python Data Engineer", remote_type="remote")
    second = make_raw(
        external_id="2", title="Data Engineer (Python)", location="Spain", remote_type="remote"
    )
    sync_source(db, FakeConnector("a", [first]), deps, FORCE)
    run = sync_source(db, FakeConnector("b", [second]), deps, FORCE)

    assert (
        run.duplicates == 1
    )  # different titles and "location", but both remote and near-identical


def test_different_jobs_at_same_company_are_not_duplicates(db: Session) -> None:
    deps = make_deps()
    sync_source(
        db, FakeConnector("a", [make_raw(external_id="1", title="Data Engineer")]), deps, FORCE
    )
    run = sync_source(
        db, FakeConnector("b", [make_raw(external_id="2", title="Designer")]), deps, FORCE
    )

    assert run.duplicates == 0


def test_duplicate_is_released_when_original_expires(db: Session) -> None:
    deps = make_deps()
    board_a = FakeConnector(
        "a", [make_raw(external_id="1", title="QA Engineer"), make_raw(external_id="k")]
    )
    board_b = FakeConnector("b", [make_raw(external_id="2", title="QA Engineer")])
    sync_all(db, [board_a, board_b], deps, FORCE)
    assert all_jobs(db)["2"].duplicate_of_id is not None

    board_a.jobs = [board_a.jobs[1]]  # the original is taken down
    sync_all(db, [board_a], deps, SyncOptions(force=True, expire_guard_ratio=0))

    assert all_jobs(db)["2"].duplicate_of_id is None

"""Tests for the hand-written SQL in jobmatch/db/sql/ (documented in docs/queries.md).

Each test seeds a handful of rows where the right answer can be worked out
by hand, runs the query, and checks the exact result.
"""

from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from sqlalchemy.orm import Session

from jobmatch.db.models import Interaction, Job, JobSkill, UserSkill
from jobmatch.db.queries import QUERY_NAMES, load_sql, run_query
from tests.factories import NOW, make_company, make_job, make_skill, make_source, make_user

DOCS = Path(__file__).resolve().parents[1] / "docs" / "queries.md"


def test_docs_show_exactly_the_sql_that_runs() -> None:
    docs = DOCS.read_text(encoding="utf-8")
    for name in QUERY_NAMES:
        assert load_sql(name).strip() in docs, f"{name}.sql differs from docs/queries.md"


def test_top_skills_this_week(db: Session) -> None:
    source = make_source(db)
    python = make_skill(db, "python")
    sql = make_skill(db, "sql")
    rust = make_skill(db, "rust")

    recent_1 = make_job(db, source, posted_at=NOW - timedelta(days=1))
    recent_2 = make_job(db, source, posted_at=NOW - timedelta(days=3))
    old = make_job(db, source, posted_at=NOW - timedelta(days=30))
    expired = make_job(db, source, posted_at=NOW - timedelta(days=2), status="expired")

    db.add_all(
        [
            JobSkill(job_id=recent_1.id, skill_id=python.id, required=True),
            JobSkill(job_id=recent_2.id, skill_id=python.id, required=False),
            JobSkill(job_id=recent_1.id, skill_id=sql.id, required=True),
            JobSkill(job_id=old.id, skill_id=rust.id),  # too old: not counted
            JobSkill(job_id=expired.id, skill_id=rust.id),  # expired: not counted
        ]
    )
    db.flush()

    rows = run_query(db, "top_skills_this_week", now=NOW, limit=10)

    assert [tuple(r) for r in rows] == [("python", 2, 1), ("sql", 1, 1)]


def test_apply_rate_by_remote_type(db: Session) -> None:
    source = make_source(db)
    user = make_user(db)
    remote_jobs = [make_job(db, source, remote_type="remote") for _ in range(4)]
    onsite_job = make_job(db, source, remote_type="onsite")

    events = [(job, "view") for job in remote_jobs]  # viewed 4 remote jobs
    events += [(remote_jobs[0], "view")]  # a repeat view must not count twice
    events += [(remote_jobs[0], "apply")]  # applied to 1 of them
    events += [(onsite_job, "view")]  # viewed 1 onsite job, never applied
    db.add_all(Interaction(user_id=user.id, job_id=job.id, type=t) for job, t in events)
    db.flush()

    rows = run_query(db, "apply_rate_by_remote_type", user_id=user.id)

    assert [tuple(r) for r in rows] == [
        ("remote", 4, 1, Decimal("0.25")),
        ("onsite", 1, 0, Decimal("0.00")),
    ]


def test_expire_stale_jobs_is_idempotent(db: Session) -> None:
    source = make_source(db)
    past_expiry = make_job(db, source, expires_at=NOW - timedelta(hours=1))
    future_expiry = make_job(db, source, expires_at=NOW + timedelta(days=5))
    too_old = make_job(db, source, posted_at=NOW - timedelta(days=61))
    recent = make_job(db, source, posted_at=NOW - timedelta(days=10))

    first = run_query(db, "expire_stale_jobs", now=NOW, max_age_days=60)
    second = run_query(db, "expire_stale_jobs", now=NOW, max_age_days=60)

    assert sorted(r.id for r in first) == sorted([past_expiry.id, too_old.id])
    assert second == []  # nothing left to expire
    db.expire_all()  # re-read rows from the database
    assert db.get(Job, future_expiry.id).status == "active"  # type: ignore[union-attr]
    assert db.get(Job, recent.id).status == "active"  # type: ignore[union-attr]


def test_salary_percentiles_by_seniority(db: Session) -> None:
    source = make_source(db)
    # Midpoints: senior 80k, 100k, 120k; junior 40k. One USD job is ignored.
    for low, high in [(70_000, 90_000), (90_000, 110_000), (110_000, 130_000)]:
        make_job(db, source, seniority="senior", currency="EUR", salary_min=low, salary_max=high)
    make_job(db, source, seniority="junior", currency="EUR", salary_min=35_000, salary_max=45_000)
    make_job(db, source, seniority="senior", currency="USD", salary_min=1, salary_max=2)

    rows = run_query(db, "salary_percentiles_by_seniority", currency="EUR")

    # Junior is listed before senior (career order, not alphabetical).
    assert [tuple(r) for r in rows] == [
        ("junior", 1, 40_000, 40_000, 40_000),
        ("senior", 3, 90_000, 100_000, 110_000),
    ]


def test_user_skill_gap(db: Session) -> None:
    source = make_source(db)
    user = make_user(db)
    python, docker, k8s, go = (make_skill(db, n) for n in ("python", "docker", "kubernetes", "go"))
    saved_1, saved_2, dismissed = (make_job(db, source) for _ in range(3))

    db.add_all(
        [
            UserSkill(user_id=user.id, skill_id=python.id),  # user already has python
            JobSkill(job_id=saved_1.id, skill_id=python.id),
            JobSkill(job_id=saved_1.id, skill_id=docker.id),
            JobSkill(job_id=saved_2.id, skill_id=docker.id),
            JobSkill(job_id=saved_2.id, skill_id=k8s.id),
            JobSkill(job_id=saved_2.id, skill_id=go.id, required=False),  # optional: ignored
            JobSkill(job_id=dismissed.id, skill_id=go.id),  # job not liked: ignored
            Interaction(user_id=user.id, job_id=saved_1.id, type="save"),
            Interaction(user_id=user.id, job_id=saved_2.id, type="apply"),
            Interaction(user_id=user.id, job_id=dismissed.id, type="dismiss"),
        ]
    )
    db.flush()

    rows = run_query(db, "user_skill_gap", user_id=user.id, limit=10)

    assert [tuple(r) for r in rows] == [("docker", 2), ("kubernetes", 1)]


def test_cross_source_duplicates(db: Session) -> None:
    board_a, board_b = make_source(db), make_source(db)
    acme = make_company(db, "Acme")
    other = make_company(db, "Other")

    original = make_job(db, board_a, company_id=acme.id, title="Data Engineer", location="Berlin")
    copy = make_job(db, board_b, company_id=acme.id, title="data engineer", location="BERLIN")
    # Same source as `original`, so not its duplicate, but it IS a duplicate of `copy`.
    twin = make_job(db, board_a, company_id=acme.id, title="Data Engineer", location="Berlin")
    # Not duplicates of anything: different company / different city.
    make_job(db, board_b, company_id=other.id, title="Data Engineer", location="Berlin")
    make_job(db, board_b, company_id=acme.id, title="Data Engineer", location="Munich")

    rows = run_query(db, "cross_source_duplicates")

    # Each pair is reported once, with the lower id first.
    assert [(r.job_id, r.duplicate_id) for r in rows] == [
        (original.id, copy.id),
        (copy.id, twin.id),
    ]

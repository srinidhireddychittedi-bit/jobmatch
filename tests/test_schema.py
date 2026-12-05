"""Database schema tests: migrations, constraints, full-text and vector search.

These run against real Postgres + pgvector (see conftest.py).
"""

import pytest
from alembic import command
from sqlalchemy import Engine, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from jobmatch.db.models import EMBEDDING_DIM, Feedback, Job, JobEmbedding
from tests.conftest import alembic_config
from tests.factories import make_job, make_source, make_user


def test_migrations_match_models(engine: Engine, test_database_url: str) -> None:
    # Raises if a model was changed without writing a migration for it.
    command.check(alembic_config(test_database_url))


def test_same_external_id_twice_from_one_source_is_rejected(db: Session) -> None:
    source = make_source(db)
    make_job(db, source, external_id="abc")

    with pytest.raises(IntegrityError):
        make_job(db, source, external_id="abc")


def test_same_external_id_on_two_sources_is_allowed(db: Session) -> None:
    make_job(db, make_source(db), external_id="abc")
    make_job(db, make_source(db), external_id="abc")  # no error


def test_salary_min_above_max_is_rejected(db: Session) -> None:
    with pytest.raises(IntegrityError, match="salary_range_valid"):
        make_job(db, make_source(db), salary_min=90_000, salary_max=50_000)


def test_unknown_remote_type_is_rejected(db: Session) -> None:
    with pytest.raises(IntegrityError, match="remote_type_allowed"):
        make_job(db, make_source(db), remote_type="sometimes")


def test_email_uniqueness_ignores_case(db: Session) -> None:
    make_user(db, "Ada@Example.com")

    with pytest.raises(IntegrityError):
        make_user(db, "ada@example.com")


def test_feedback_needs_exactly_one_target(db: Session) -> None:
    user = make_user(db)
    db.add(Feedback(user_id=user.id, rating=1))  # neither job nor message

    with pytest.raises(IntegrityError, match="exactly_one_target"):
        db.flush()


def test_search_vector_is_generated_and_ranks_title_matches_first(db: Session) -> None:
    source = make_source(db)
    in_title = make_job(db, source, title="Python Developer", description="Build APIs.")
    in_body = make_job(db, source, title="Backend Engineer", description="We use Python daily.")
    make_job(db, source, title="Designer", description="Figma and colour.")

    q = func.websearch_to_tsquery("english", "python")
    rows = db.execute(
        select(Job.id)
        .where(Job.search_vector.op("@@")(q))
        .order_by(func.ts_rank(Job.search_vector, q).desc())
    ).all()

    # Both Python jobs match; the title match (weight A) ranks above the body match (B).
    assert [r.id for r in rows] == [in_title.id, in_body.id]


def test_vector_search_returns_nearest_by_cosine_distance(db: Session) -> None:
    source = make_source(db)

    def unit_vector(position: int) -> list[float]:
        v = [0.0] * EMBEDDING_DIM
        v[position] = 1.0
        return v

    near = make_job(db, source)
    far = make_job(db, source)
    db.add_all(
        [
            JobEmbedding(
                job_id=near.id,
                model_name="test",
                embedding=unit_vector(0),
                content_hash=near.content_hash,
            ),
            JobEmbedding(
                job_id=far.id,
                model_name="test",
                embedding=unit_vector(1),
                content_hash=far.content_hash,
            ),
        ]
    )
    db.flush()

    query = [0.9, 0.1] + [0.0] * (EMBEDDING_DIM - 2)
    rows = db.execute(
        select(JobEmbedding.job_id).order_by(JobEmbedding.embedding.cosine_distance(query))
    ).all()

    assert [r.job_id for r in rows] == [near.id, far.id]


def test_hnsw_index_exists(db: Session) -> None:
    indexdef = db.execute(
        text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_job_embeddings_embedding_hnsw'")
    ).scalar_one()

    assert "USING hnsw" in indexdef
    assert "vector_cosine_ops" in indexdef

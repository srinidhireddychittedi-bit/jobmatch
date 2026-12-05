"""Stage 1 of recommendations: cheaply collect a few hundred plausible jobs.

Scoring every active job for every request would work at 1k jobs but not at
1M, so recommenders split into "candidate generation" (fast, broad, high
recall) and "ranking" (slower, precise, on the candidates only).

Three generators, each good at something different:
  profile  nearest jobs to the profile embedding    finds similar roles by meaning
  skills   most required skills in common (SQL)     finds jobs the user is qualified for
  saved    nearest jobs to the user's saved jobs    learns from behaviour, not the resume
The union goes to ranking. Each job remembers which generators found it,
which the explanation shows ("found because it's similar to jobs you saved").
"""

from collections.abc import Sequence

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from jobmatch.db.models import EMBEDDING_DIM, Job, JobEmbedding, JobSkill
from jobmatch.search.retrieval import vector_ids

PROFILE_CANDIDATES = 200
SKILL_CANDIDATES = 100
SAVED_CANDIDATES = 100


def skill_overlap_ids(
    session: Session, skill_ids: set[int], conditions: Sequence[ColumnElement[bool]], limit: int
) -> list[int]:
    """Jobs sharing the most REQUIRED skills with the user, then the most skills overall.

    One GROUP BY over job_skills; the (skill_id) index finds the rows for
    the user's skills without scanning the table.
    """
    if not skill_ids:
        return []
    required_in_common = func.count().filter(JobSkill.required)
    stmt = (
        select(Job.id)
        .join(JobSkill, JobSkill.job_id == Job.id)
        .where(JobSkill.skill_id.in_(skill_ids), *conditions)
        .group_by(Job.id)
        .order_by(required_in_common.desc(), func.count().desc(), Job.id)
        .limit(limit)
    )
    return list(session.scalars(stmt))


def mean_embedding(session: Session, job_ids: Sequence[int], model_name: str) -> list[float] | None:
    """The average ("centroid") of some jobs' embeddings: what they have in common.

    pgvector's avg() aggregate works on vectors directly. The average of unit
    vectors isn't unit length, but cosine distance ignores length, so it
    doesn't need normalising.
    Docs: https://github.com/pgvector/pgvector (vector functions: avg)
    """
    if not job_ids:
        return None
    value = session.scalar(
        # type_: tells SQLAlchemy the result is a vector, so it's converted like the column.
        select(func.avg(JobEmbedding.embedding, type_=VECTOR(EMBEDDING_DIM))).where(
            JobEmbedding.job_id.in_(job_ids), JobEmbedding.model_name == model_name
        )
    )
    return None if value is None else [float(x) for x in value]


def generate(
    session: Session,
    *,
    profile_vector: list[float],
    skill_ids: set[int],
    saved_vector: list[float] | None,
    model_name: str,
    conditions: Sequence[ColumnElement[bool]],
) -> dict[int, list[str]]:
    """job id -> the generators that found it, in a stable order."""
    found: dict[int, list[str]] = {}

    def add(ids: list[int], source: str) -> None:
        for job_id in ids:
            found.setdefault(job_id, []).append(source)

    add(vector_ids(session, profile_vector, model_name, conditions, PROFILE_CANDIDATES), "profile")
    add(skill_overlap_ids(session, skill_ids, conditions, SKILL_CANDIDATES), "skills")
    if saved_vector is not None:
        add(vector_ids(session, saved_vector, model_name, conditions, SAVED_CANDIDATES), "saved")
    return found

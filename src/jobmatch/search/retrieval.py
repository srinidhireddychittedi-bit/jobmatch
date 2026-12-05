"""The two retrievers and how their rankings are combined.

  full-text  Postgres `websearch_to_tsquery` + `ts_rank` on jobs.search_vector.
             Good at exact words: "Kotlin", "SRE", a company name.
  vector     pgvector cosine distance between the query embedding and job
             embeddings. Good at meaning: "backend" ~ "server-side", "ML" ~
             "machine learning", even when no word is shared.
  hybrid     both, merged with Reciprocal Rank Fusion (RRF).

Hard filters are applied INSIDE each retriever's SQL, not after fusion. If
we fetched the top 100 by relevance and filtered afterwards, a selective
filter ("remote, senior, posted this week") could leave almost nothing,
even though plenty of matching jobs exist further down the list.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import ColumnElement, func, select, text
from sqlalchemy.orm import Session

from jobmatch.db.models import Job, JobEmbedding

# How many candidates each retriever contributes to fusion. Enough for a
# reranker to work with (it sees the top 50) without slow queries.
CANDIDATES_PER_RETRIEVER = 100

# The RRF constant from the original paper (Cormack, Clarke & Büttcher, 2009),
# also the default in Elasticsearch, OpenSearch and others. A larger k flattens
# the difference between ranks 1 and 10; 60 is a well-tested middle ground.
RRF_K = 60

# pgvector HNSW search width (default 40). Higher = better recall, slower.
# Must be at least the number of rows we want back.
HNSW_EF_SEARCH = 200


@dataclass
class Candidate:
    """A job found by retrieval, with where it ranked in each list (1-based)."""

    job_id: int
    score: float
    fulltext_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None  # set only when the cross-encoder ran


def fulltext_ids(
    session: Session, query: str, conditions: Sequence[ColumnElement[bool]], limit: int
) -> list[int]:
    """Job ids ranked by full-text relevance.

    websearch_to_tsquery understands what people type into search boxes:
    words are ANDed, "quoted phrases" stay together, `-word` excludes, `or`
    works, and it never raises a syntax error on odd input (to_tsquery would).
    Docs: https://www.postgresql.org/docs/current/textsearch-controls.html
    'english' must match the config used to build jobs.search_vector, so
    "engineers" and "engineering" are both stemmed to "engin".

    ts_rank weighs title matches (weight A) above description matches (B).
    """
    tsquery = func.websearch_to_tsquery("english", query)
    rank = func.ts_rank(Job.search_vector, tsquery)
    stmt = (
        select(Job.id)
        .where(Job.search_vector.op("@@")(tsquery), *conditions)
        .order_by(rank.desc(), Job.id)  # Job.id: a stable tie-break, so results are repeatable
        .limit(limit)
    )
    return list(session.scalars(stmt))


def vector_ids(
    session: Session,
    query_vector: list[float],
    model_name: str,
    conditions: Sequence[ColumnElement[bool]],
    limit: int,
) -> list[int]:
    """Job ids ranked by cosine similarity to the query embedding.

    Filtering + approximate (HNSW) indexes: by default pgvector scans the
    index for `ef_search` nearest rows and only THEN applies the WHERE
    clause, so a filter matching 10% of jobs leaves ~4 of 40 rows.
    "Iterative index scans" (pgvector >= 0.8.0) keep scanning until LIMIT
    rows pass the filter. `relaxed_order` is faster and finds more rows but
    may return them slightly out of order, so we sort by distance again.
    Docs: https://github.com/pgvector/pgvector#iterative-index-scans

    SET LOCAL lasts until the end of the current transaction only.
    """
    session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    session.execute(text(f"SET LOCAL hnsw.ef_search = {int(HNSW_EF_SEARCH)}"))

    distance = JobEmbedding.embedding.cosine_distance(query_vector)
    stmt = (
        select(Job.id, distance.label("distance"))
        .join(JobEmbedding, JobEmbedding.job_id == Job.id)
        .where(JobEmbedding.model_name == model_name, *conditions)
        .order_by(distance)
        .limit(limit)
    )
    rows = session.execute(stmt).all()
    # Re-sort: relaxed_order may hand rows back slightly out of order.
    return [row.id for row in sorted(rows, key=lambda row: (row.distance, row.id))]


def newest_ids(
    session: Session, conditions: Sequence[ColumnElement[bool]], limit: int
) -> list[int]:
    """Filter-only "search" (no words, e.g. "remote jobs in Europe"): newest first."""
    stmt = (
        select(Job.id)
        .where(*conditions)
        .order_by(Job.posted_at.desc().nulls_last(), Job.id.desc())
        .limit(limit)
    )
    return list(session.scalars(stmt))


def reciprocal_rank_fusion(
    fulltext: Sequence[int], vector: Sequence[int], k: int = RRF_K
) -> list[Candidate]:
    """Merge two ranked lists into one.

    Each job scores sum(1 / (k + rank)) over the lists it appears in. Only
    ranks are used, never raw scores, which is the point: ts_rank values and
    cosine distances are on unrelated scales and can't be added directly.
    A job near the top of both lists beats one at the top of only one.

    Example with k=60: rank 1 in both -> 2/61 = 0.0328;
    rank 1 in one list only -> 1/61 = 0.0164.

    Passing one empty list gives that retriever's own order unchanged,
    which is how the full-text-only and vector-only modes reuse this.
    """
    candidates: dict[int, Candidate] = {}
    for rank, job_id in enumerate(fulltext, start=1):
        candidate = candidates.setdefault(job_id, Candidate(job_id, 0.0))
        candidate.fulltext_rank = rank
        candidate.score += 1.0 / (k + rank)
    for rank, job_id in enumerate(vector, start=1):
        candidate = candidates.setdefault(job_id, Candidate(job_id, 0.0))
        candidate.vector_rank = rank
        candidate.score += 1.0 / (k + rank)
    # Highest score first; ties broken by job id so the order is deterministic.
    return sorted(candidates.values(), key=lambda c: (-c.score, c.job_id))

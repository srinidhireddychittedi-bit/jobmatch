"""The search pipeline, start to finish. The /search endpoint is a thin wrapper.

1. Understand the query: search text + filters (LLM, or rules as fallback).
2. Merge filters: ones the user set explicitly win over parsed ones.
3. Retrieve: full-text and/or vector, each with the filters in its SQL.
4. Fuse with Reciprocal Rank Fusion.
5. Optionally rerank the top 50 with a cross-encoder.
6. Log the query to query_log, return the page of results.
"""

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.db.models import Company, Job, QueryLog, Source
from jobmatch.llm.base import LLMClient
from jobmatch.llm.embeddings import Embedder
from jobmatch.search.filters import SearchFilters, filter_conditions
from jobmatch.search.query_understanding import MAX_QUERY_CHARS, understand_query
from jobmatch.search.rerank import RERANK_TOP_N, Reranker, rerank
from jobmatch.search.retrieval import (
    CANDIDATES_PER_RETRIEVER,
    Candidate,
    fulltext_ids,
    newest_ids,
    reciprocal_rank_fusion,
    vector_ids,
)

logger = logging.getLogger(__name__)

SearchMode = Literal["fulltext", "vector", "hybrid"]
SNIPPET_CHARS = 240


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(default="", max_length=MAX_QUERY_CHARS)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    mode: SearchMode = "hybrid"
    rerank: bool = False
    # Read filters out of the query text ("remote", "in Berlin", "over 60k").
    understand: bool = True
    limit: int = Field(default=20, ge=1, le=50)


class ResultScores(BaseModel):
    """Why a job ranked where it did. Ranks are 1-based; None = not found by that retriever."""

    fused: float
    fulltext_rank: int | None
    vector_rank: int | None
    rerank: float | None


class JobResult(BaseModel):
    id: int
    title: str
    company: str | None
    location: str | None
    remote_type: str | None
    seniority: str | None
    employment_type: str | None
    salary_min: int | None
    salary_max: int | None
    currency: str | None
    posted_at: datetime | None
    url: str
    source: str
    attribution: str | None  # shown next to the job, as each source's terms ask
    snippet: str
    scores: ResultScores


class SearchResponse(BaseModel):
    query_id: int
    query: str
    search_text: str
    parsed_by: Literal["llm", "rules", "none"]
    filters: SearchFilters  # the filters actually applied
    mode: str  # what actually ran, e.g. "hybrid_rerank", or "browse" with no search words
    results: list[JobResult]
    latency_ms: int


@dataclass
class SearchServices:
    """The models search needs. Built once per process (api/deps.py), faked in tests."""

    embedder: Embedder
    llm: LLMClient | None
    reranker: Reranker | None


def search(
    session: Session,
    request: SearchRequest,
    services: SearchServices,
    *,
    user_id: int | None = None,
    now: datetime | None = None,
) -> SearchResponse:
    started = time.perf_counter()
    now = now or datetime.now(UTC)

    # 1-2. Understand the query and merge filters.
    search_text = request.query.strip()
    parsed_filters = SearchFilters()
    parsed_by: Literal["llm", "rules", "none"] = "none"
    if request.understand and search_text:
        understanding = understand_query(search_text, services.llm)
        search_text = understanding.parsed.search_text.strip()
        parsed_filters = understanding.parsed.to_filters()
        parsed_by = understanding.method
        if understanding.usage.input_tokens:
            logger.info(
                "query understanding used the LLM",
                extra={
                    "input_tokens": understanding.usage.input_tokens,
                    "output_tokens": understanding.usage.output_tokens,
                },
            )
    filters = request.filters.merged_over(parsed_filters)
    conditions = filter_conditions(filters, now)

    # 3-4. Retrieve and fuse.
    mode: str = request.mode
    if not search_text:
        # Only filters, no words ("remote jobs in Europe"): newest matching jobs.
        mode = "browse"
        candidates = reciprocal_rank_fusion(
            newest_ids(session, conditions, CANDIDATES_PER_RETRIEVER), []
        )
    else:
        fulltext: list[int] = []
        vector: list[int] = []
        if request.mode in ("fulltext", "hybrid"):
            fulltext = fulltext_ids(session, search_text, conditions, CANDIDATES_PER_RETRIEVER)
        if request.mode in ("vector", "hybrid"):
            query_vector = services.embedder.embed_query(search_text)
            vector = vector_ids(
                session,
                query_vector,
                services.embedder.model_name,
                conditions,
                CANDIDATES_PER_RETRIEVER,
            )
        candidates = reciprocal_rank_fusion(fulltext, vector)

    # Load the rows we may show or rerank (never more than that).
    head = candidates[: max(request.limit, RERANK_TOP_N)]
    rows = _load_jobs(session, [c.job_id for c in head])

    # 5. Rerank (only when there are words to compare against).
    if request.rerank and services.reranker is not None and search_text:
        jobs = {job_id: row[0] for job_id, row in rows.items()}
        head = rerank(search_text, head, jobs, services.reranker)
        mode += "_rerank"

    page = head[: request.limit]
    results = [_to_result(candidate, *rows[candidate.job_id]) for candidate in page]
    latency_ms = round((time.perf_counter() - started) * 1000)

    # 6. Log. The search text and parse method are kept with the filters so
    # real queries can later be replayed in the relevance eval (Phase 7).
    entry = QueryLog(
        user_id=user_id,
        query=request.query,
        filters={
            "applied": filters.model_dump(mode="json", exclude_defaults=True),
            "search_text": search_text,
            "parsed_by": parsed_by,
        },
        mode=mode,
        result_ids=[result.id for result in results],
        latency_ms=latency_ms,
    )
    session.add(entry)
    # Flush, not commit: the caller owns the transaction (the API commits;
    # the agent runs this inside a savepoint).
    session.flush()

    return SearchResponse(
        query_id=entry.id,
        query=request.query,
        search_text=search_text,
        parsed_by=parsed_by,
        filters=filters,
        mode=mode,
        results=results,
        latency_ms=latency_ms,
    )


def _load_jobs(
    session: Session, job_ids: list[int]
) -> dict[int, tuple[Job, str | None, str, str | None]]:
    """job id -> (job, company name, source name, source attribution), one query."""
    if not job_ids:
        return {}
    stmt = (
        select(Job, Company.name, Source.name, Source.attribution)
        .join(Source, Source.id == Job.source_id)
        .outerjoin(Company, Company.id == Job.company_id)  # outer: company is optional
        .where(Job.id.in_(job_ids))
    )
    return {row[0].id: (row[0], row[1], row[2], row[3]) for row in session.execute(stmt)}


def _snippet(description: str) -> str:
    text = " ".join(description.split())
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


def _to_result(
    candidate: Candidate, job: Job, company: str | None, source: str, attribution: str | None
) -> JobResult:
    return JobResult(
        id=job.id,
        title=job.title,
        company=company,
        location=job.location,
        remote_type=job.remote_type,
        seniority=job.seniority,
        employment_type=job.employment_type,
        salary_min=job.salary_min,
        salary_max=job.salary_max,
        currency=job.currency,
        posted_at=job.posted_at,
        url=job.url,
        source=source,
        attribution=attribution,
        snippet=_snippet(job.description),
        scores=ResultScores(
            fused=round(candidate.score, 6),
            fulltext_rank=candidate.fulltext_rank,
            vector_rank=candidate.vector_rank,
            rerank=candidate.rerank_score,
        ),
    )

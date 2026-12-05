"""The idempotent sync job: keeps the jobs index in step with every source.

For each source:
  1. Skip if synced more recently than the source's terms allow.
  2. Fetch the current listing (with retries).
  3. Upsert jobs by (source_id, external_id). content_hash tells new /
     changed / unchanged apart; unchanged jobs cost nothing.
  4. Expire jobs missing from the listing, but only if the fetch was
     complete and not suspiciously small (a half-broken API response must
     not wipe out the index).
  5. LLM extraction for jobs whose content changed (cached by content_hash, capped per run).
  6. Embed jobs whose embedding is missing or stale.
  7. Mark cross-source duplicates.
Then, once for all sources: expire jobs past expires_at or too old.

"Idempotent" means running it twice in a row changes nothing the second
time: no new rows, no LLM calls, no embedding work (tested).

Steps 5 and 6 find their work with a query ("jobs whose extraction_hash /
embedding hash differs from content_hash"), not from in-memory state. If a
sync crashes halfway, the next run simply picks up what's left.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

import httpx
from sqlalchemy import and_, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jobmatch.db.models import Company, IngestRun, Job, JobEmbedding, JobSkill, Source
from jobmatch.db.queries import run_query
from jobmatch.ingest.connectors.base import Connector, RawJob
from jobmatch.ingest.enrich import (
    JobValues,
    build_job_values,
    embedding_text,
    payload_to_raw,
    raw_content_hash,
)
from jobmatch.ingest.extraction import cached_extraction, extract
from jobmatch.ingest.http import SourceFetchError
from jobmatch.ingest.skills import SkillMatcher
from jobmatch.ingest.text import normalize_company_name, normalize_location, normalize_title
from jobmatch.llm.base import LLMClient, LLMError
from jobmatch.llm.embeddings import Embedder
from jobmatch.llm.pricing import estimate_cost_usd
from jobmatch.llm.structured import StructuredOutputError

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class SyncDeps:
    """Everything the sync talks to, passed in so tests can supply fakes."""

    http: httpx.Client
    llm: LLMClient | None  # None -> skip LLM extraction (rules and tags still apply)
    embedder: Embedder
    now: Callable[[], datetime] = utc_now


@dataclass
class SyncOptions:
    force: bool = False  # ignore the per-source minimum interval
    max_extractions_per_source: int = 200  # cost cap per run
    max_age_days: int = 60
    # Skip "missing -> expired" if a complete fetch returned fewer than this
    # share of the jobs we currently hold as active for that source.
    expire_guard_ratio: float = 0.5
    # Cosine similarity above which two same-company postings count as the same job.
    # A starting guess, to be tuned against labelled pairs (Phase 7).
    dedup_similarity: float = 0.95


@dataclass
class SyncReport:
    runs: list[IngestRun] = field(default_factory=list)
    stale_expired: int = 0


# --- Entry points ------------------------------------------------------------------


def sync_all(
    session: Session, connectors: Sequence[Connector], deps: SyncDeps, options: SyncOptions
) -> SyncReport:
    report = SyncReport()
    for connector in connectors:
        # One source failing must not stop the others.
        report.runs.append(sync_source(session, connector, deps, options))

    expired = run_query(
        session, "expire_stale_jobs", now=deps.now(), max_age_days=options.max_age_days
    )
    report.stale_expired = len(expired)
    release_duplicates_of_expired(session)
    session.commit()
    logger.info("stale jobs expired", extra={"count": report.stale_expired})
    return report


def sync_source(
    session: Session, connector: Connector, deps: SyncDeps, options: SyncOptions
) -> IngestRun:
    now = deps.now()
    source = ensure_source(session, connector)

    if (
        not options.force
        and source.last_synced_at is not None
        and now - source.last_synced_at < connector.min_sync_interval
    ):
        run = IngestRun(source_id=source.id, status="skipped", started_at=now, finished_at=now)
        session.add(run)
        session.commit()
        logger.info("source skipped: synced recently", extra={"source": connector.name})
        return run

    run = IngestRun(source_id=source.id, status="running", started_at=now)
    session.add(run)
    session.commit()  # the run is visible (status=running) while it works

    try:
        try:
            result = connector.fetch(deps.http)
        except SourceFetchError as exc:
            # Nothing was fetched, so nothing is expired: an outage at the
            # source must never look like "all jobs were removed".
            return _finish(session, run, deps, status="failed", error=str(exc))

        run.fetched = len(result.jobs)
        run.complete_listing = result.complete
        matcher = SkillMatcher(session)

        upsert_jobs(session, source, result.jobs, run, matcher, now)
        session.commit()

        if result.complete:
            seen = {raw.external_id for raw in result.jobs}
            run.expired = expire_missing(session, source, seen, now, options.expire_guard_ratio)
            session.commit()

        extract_pending(session, source, deps.llm, matcher, run, options)
        embedded_ids = embed_pending(session, source, deps.embedder, run, now)
        run.duplicates = mark_duplicates(
            session, embedded_ids, deps.embedder.model_name, options.dedup_similarity
        )

        source.last_synced_at = now
        return _finish(session, run, deps, status="succeeded")
    except Exception as exc:
        # Unexpected bug or DB error: record it on the run, then re-raise so
        # it's loud. sync_all doesn't catch it -> the CLI exits non-zero.
        session.rollback()
        _finish(session, run, deps, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


def add_cost(run: IngestRun, cost_usd: float) -> None:
    # Decimal, matching the NUMERIC column: summing floats drifts by fractions of a cent.
    run.cost_usd = (run.cost_usd or Decimal(0)) + Decimal(str(cost_usd))


def _finish(
    session: Session, run: IngestRun, deps: SyncDeps, *, status: str, error: str | None = None
) -> IngestRun:
    run.status = status
    run.error = error
    run.finished_at = deps.now()
    session.commit()
    log = logger.warning if status == "failed" else logger.info
    log(
        "source sync finished",
        extra={
            "source_id": run.source_id,
            "status": status,
            "error": error,
            "fetched": run.fetched,
            "new": run.new,
            "updated": run.updated,
            "unchanged": run.unchanged,
            "expired": run.expired,
            "duplicates": run.duplicates,
            "extracted": run.extracted,
            "extraction_cache_hits": run.extraction_cache_hits,
            "embedded": run.embedded,
            "failed": run.failed,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
            "cost_usd": float(run.cost_usd or 0),
        },
    )
    return run


# --- Steps ----------------------------------------------------------------------------


def ensure_source(session: Session, connector: Connector) -> Source:
    source = session.scalar(select(Source).where(Source.name == connector.name))
    if source is None:
        source = Source(name=connector.name, base_url=connector.base_url)
        session.add(source)
    # Keep terms and attribution in step with the code on every run.
    source.base_url = connector.base_url
    source.terms_url = connector.terms_url
    source.attribution = connector.attribution
    session.flush()
    return source


def get_or_create_company(session: Session, name: str, cache: dict[str, int]) -> int | None:
    normalized = normalize_company_name(name)
    if not normalized:
        return None
    if normalized not in cache:
        # INSERT ... ON CONFLICT DO NOTHING, then SELECT: correct even if
        # another process inserted the same company a moment ago.
        session.execute(
            insert(Company)
            .values(name=name, normalized_name=normalized)
            .on_conflict_do_nothing(index_elements=[Company.normalized_name])
        )
        company_id = session.scalar(select(Company.id).where(Company.normalized_name == normalized))
        assert company_id is not None
        cache[normalized] = company_id
    return cache[normalized]


def upsert_jobs(
    session: Session,
    source: Source,
    raw_jobs: list[RawJob],
    run: IngestRun,
    matcher: SkillMatcher,
    now: datetime,
) -> None:
    # A listing can contain the same posting twice (pages shift while we
    # paginate). Keep the first copy.
    unique: dict[str, RawJob] = {}
    for raw in raw_jobs:
        unique.setdefault(raw.external_id, raw)

    existing = {
        job.external_id: job
        for job in session.scalars(
            select(Job).where(Job.source_id == source.id, Job.external_id.in_(list(unique)))
        )
    }
    companies: dict[str, int] = {}

    for raw in unique.values():
        try:
            # A savepoint per job: one malformed posting rolls back only itself.
            with session.begin_nested():
                _upsert_one(
                    session,
                    source,
                    raw,
                    existing.get(raw.external_id),
                    run,
                    matcher,
                    now,
                    companies,
                )
        except Exception:
            run.failed += 1
            logger.exception(
                "failed to store job", extra={"source": source.name, "external_id": raw.external_id}
            )


def _upsert_one(
    session: Session,
    source: Source,
    raw: RawJob,
    job: Job | None,
    run: IngestRun,
    matcher: SkillMatcher,
    now: datetime,
    companies: dict[str, int],
) -> None:
    new_hash = raw_content_hash(raw)

    if job is not None and job.content_hash == new_hash:
        if job.status == "expired" and (job.expires_at is None or job.expires_at > now):
            job.status = "active"  # it's back in the listing: reactivate
            run.updated += 1
        else:
            run.unchanged += 1
        return

    # New or changed. If this exact content was extracted before, reuse it for free.
    extraction = cached_extraction(session, raw)
    values = build_job_values(raw, extraction)
    company_id = get_or_create_company(session, raw.company_name, companies)

    if job is None:
        job = Job(source_id=source.id, external_id=raw.external_id, **values.columns)
        session.add(job)
        run.new += 1
    else:
        for column, value in values.columns.items():
            setattr(job, column, value)
        job.status = "active"
        job.duplicate_of_id = None  # content changed: re-check for duplicates
        run.updated += 1
    job.company_id = company_id
    job.extraction_hash = new_hash if extraction is not None else None
    if extraction is not None:
        run.extraction_cache_hits += 1
    session.flush()  # assigns job.id for new rows
    replace_job_skills(session, job.id, values, matcher)


def replace_job_skills(
    session: Session, job_id: int, values: JobValues, matcher: SkillMatcher
) -> None:
    skills: dict[int, bool] = {}  # skill_id -> required
    for name in values.required_skills:
        if (skill_id := matcher.match(name)) is not None:
            skills[skill_id] = True
    for name in values.optional_skills:
        if (skill_id := matcher.match(name)) is not None:
            skills.setdefault(skill_id, False)  # never downgrade a required skill

    session.query(JobSkill).filter(JobSkill.job_id == job_id).delete()
    session.add_all(
        JobSkill(job_id=job_id, skill_id=skill_id, required=required)
        for skill_id, required in skills.items()
    )


def expire_missing(
    session: Session, source: Source, seen: set[str], now: datetime, guard_ratio: float
) -> int:
    active = session.execute(
        select(Job.id, Job.external_id).where(Job.source_id == source.id, Job.status == "active")
    ).all()
    if active and len(seen) < guard_ratio * len(active):
        logger.warning(
            "fetched far fewer jobs than are active; not expiring missing jobs",
            extra={"source": source.name, "fetched": len(seen), "active": len(active)},
        )
        return 0
    missing = [row.id for row in active if row.external_id not in seen]
    if missing:
        session.execute(
            update(Job).where(Job.id.in_(missing)).values(status="expired", updated_at=now)
        )
    return len(missing)


def release_duplicates_of_expired(session: Session) -> None:
    """If the original of a duplicate expires, show the duplicate again."""
    session.execute(
        text(
            "UPDATE jobs SET duplicate_of_id = NULL "
            "WHERE duplicate_of_id IN (SELECT id FROM jobs WHERE status = 'expired')"
        )
    )


def extract_pending(
    session: Session,
    source: Source,
    llm: LLMClient | None,
    matcher: SkillMatcher,
    run: IngestRun,
    options: SyncOptions,
) -> None:
    if llm is None:
        return
    pending = session.scalars(
        select(Job)
        .where(
            Job.source_id == source.id,
            Job.status == "active",
            or_(Job.extraction_hash.is_(None), Job.extraction_hash != Job.content_hash),
        )
        .order_by(Job.posted_at.desc().nulls_last())  # newest first, if the cap cuts in
        .limit(options.max_extractions_per_source)
    ).all()

    for job in pending:
        raw = payload_to_raw(job.source_payload)
        try:
            outcome = extract(session, llm, raw)
        except (LLMError, StructuredOutputError) as exc:
            run.failed += 1
            if isinstance(exc, StructuredOutputError):  # tokens were still spent
                run.input_tokens += exc.usage.input_tokens
                run.output_tokens += exc.usage.output_tokens
                add_cost(run, estimate_cost_usd(llm.model, exc.usage))
            logger.warning("extraction failed", extra={"job_id": job.id, "error": str(exc)})
            continue

        values = build_job_values(raw, outcome.extraction)
        for column, value in values.columns.items():
            setattr(job, column, value)
        job.extraction_hash = job.content_hash
        replace_job_skills(session, job.id, values, matcher)

        if outcome.cache_hit:
            run.extraction_cache_hits += 1
        else:
            run.extracted += 1
        run.input_tokens += outcome.usage.input_tokens
        run.output_tokens += outcome.usage.output_tokens
        add_cost(run, outcome.cost_usd)
        session.commit()  # checkpoint: finished (and paid-for) work survives a crash


def backfill_extractions(session: Session, llm: LLMClient, max_per_source: int) -> IngestRun:
    """Run queued LLM extractions for every source, without fetching anything.

    For catching up after rate limits, or after bumping PROMPT_VERSION. The
    returned IngestRun is only a holder for the counters: it is never added
    to the session, because no source was synced.
    """
    totals = IngestRun(
        extracted=0, extraction_cache_hits=0, failed=0, input_tokens=0, output_tokens=0,
        cost_usd=Decimal(0),
    )  # fmt: skip
    matcher = SkillMatcher(session)
    options = SyncOptions(max_extractions_per_source=max_per_source)
    for source in session.scalars(select(Source).order_by(Source.id)):
        extract_pending(session, source, llm, matcher, totals, options)
    return totals


def embed_pending(
    session: Session, source: Source, embedder: Embedder, run: IngestRun, now: datetime
) -> list[int]:
    """Embed active jobs whose embedding is missing or older than their content."""
    rows = session.execute(
        select(Job.id, Job.title, Job.location, Job.description, Job.content_hash, Company.name)
        .outerjoin(Company, Company.id == Job.company_id)
        .outerjoin(
            JobEmbedding,
            and_(JobEmbedding.job_id == Job.id, JobEmbedding.model_name == embedder.model_name),
        )
        .where(
            Job.source_id == source.id,
            Job.status == "active",
            or_(JobEmbedding.job_id.is_(None), JobEmbedding.content_hash != Job.content_hash),
        )
        .order_by(Job.id)
    ).all()

    embedded: list[int] = []
    for start in range(0, len(rows), EMBED_BATCH_SIZE):
        batch = rows[start : start + EMBED_BATCH_SIZE]
        vectors = embedder.embed_documents(
            [embedding_text(r.title, r.name or "", r.location, r.description) for r in batch]
        )
        for row, vector in zip(batch, vectors, strict=True):
            statement = insert(JobEmbedding).values(
                job_id=row.id,
                model_name=embedder.model_name,
                embedding=vector,
                content_hash=row.content_hash,
                embedded_at=now,
            )
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=[JobEmbedding.job_id, JobEmbedding.model_name],
                    set_={
                        "embedding": statement.excluded.embedding,
                        "content_hash": statement.excluded.content_hash,
                        "embedded_at": statement.excluded.embedded_at,
                    },
                )
            )
            embedded.append(row.id)
        run.embedded += len(batch)
        session.commit()
    return embedded


def mark_duplicates(session: Session, job_ids: list[int], model_name: str, threshold: float) -> int:
    """Mark postings that are the same job as an active job on another source.

    Same company is required. Then either the normalised titles match, or the
    embeddings are nearly identical. Location must match too, unless both are
    remote (remote boards describe location too differently to compare).
    The newer posting (higher id) points at the older one.
    """
    marked = 0
    for job_id in job_ids:
        job = session.get(Job, job_id)
        if job is None or job.status != "active" or job.company_id is None or job.duplicate_of_id:
            continue
        own = session.get(JobEmbedding, (job.id, model_name))
        if own is None:
            continue
        candidates = session.execute(
            select(
                Job.id,
                Job.title,
                Job.location,
                Job.remote_type,
                (1 - JobEmbedding.embedding.cosine_distance(own.embedding)).label("similarity"),
            )
            .join(
                JobEmbedding,
                and_(JobEmbedding.job_id == Job.id, JobEmbedding.model_name == model_name),
            )
            .where(
                Job.company_id == job.company_id,
                Job.source_id != job.source_id,
                Job.status == "active",
                Job.duplicate_of_id.is_(None),
                Job.id != job.id,
            )
            .order_by(Job.id)
        ).all()

        for candidate in candidates:
            both_remote = job.remote_type == "remote" and candidate.remote_type == "remote"
            same_place = both_remote or (
                normalize_location(job.location) == normalize_location(candidate.location)
            )
            same_title = normalize_title(job.title) == normalize_title(candidate.title)
            if same_place and (same_title or candidate.similarity >= threshold):
                original_id, duplicate_id = sorted((job.id, candidate.id))
                session.execute(
                    update(Job).where(Job.id == duplicate_id).values(duplicate_of_id=original_id)
                )
                marked += 1
                break
    session.commit()
    return marked

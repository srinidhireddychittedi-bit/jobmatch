"""SQLAlchemy ORM models: the whole database schema in one file.

Read docs/schema.md alongside this file: it explains *why* each table,
column type, constraint and index exists.

Conventions used everywhere:
  - Primary keys are auto-incrementing BIGINTs (BIGSERIAL): 64-bit, so they never run out.
  - Times are TIMESTAMPTZ (timezone-aware) and default to now() on the server.
  - Small fixed sets of values ("enums") are TEXT + a CHECK constraint, not
    Postgres ENUM types: adding a value later is a one-line migration.
  - Embeddings are pgvector `vector(384)`, the output size of BAAI/bge-small-en-v1.5.

Docs:
  SQLAlchemy 2.x ORM declarative mapping: https://docs.sqlalchemy.org/en/20/orm/declarative_tables.html
  pgvector + SQLAlchemy: https://github.com/pgvector/pgvector-python#sqlalchemy
"""

from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Output dimension of the default embedding model (BAAI/bge-small-en-v1.5).
# Changing models with a different size needs a migration (see docs/schema.md).
EMBEDDING_DIM = 384

# Allowed values for the TEXT + CHECK "enum" columns.
JOB_STATUSES = ("active", "expired")
REMOTE_TYPES = ("onsite", "hybrid", "remote")
EMPLOYMENT_TYPES = ("full_time", "part_time", "contract", "internship", "temporary")
SENIORITIES = ("intern", "junior", "mid", "senior", "lead", "principal")
INTERACTION_TYPES = ("view", "save", "apply", "dismiss")
MEMORY_KINDS = ("preference", "fact")
MESSAGE_ROLES = ("system", "user", "assistant", "tool")
SKILL_LEVELS = ("beginner", "intermediate", "advanced", "expert")


def one_of(column: str, values: tuple[str, ...]) -> CheckConstraint:
    """CHECK constraint: column IS NULL or is one of `values`.

    (A CHECK passes when the expression is NULL, so NULLs are allowed unless
    the column itself is NOT NULL.)
    """
    allowed = ", ".join(f"'{v}'" for v in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"{column}_allowed")


class Base(DeclarativeBase):
    # Predictable constraint names, so Alembic migrations can refer to them
    # (e.g. to drop a constraint later) instead of relying on Postgres' auto-names.
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


def created_at_column() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


def updated_at_column() -> Mapped[datetime]:
    # onupdate only fires for ORM/Core UPDATEs that don't set the column
    # themselves. Bulk upserts (Phase 2) set updated_at explicitly.
    return mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


# --- Jobs side --------------------------------------------------------------------


class Source(Base):
    """A job board / API we ingest from."""

    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    base_url: Mapped[str] = mapped_column(Text)
    terms_url: Mapped[str | None] = mapped_column(Text)
    # Credit line we must display with this source's jobs (e.g. "Jobs from Remotive").
    attribution: Mapped[str | None] = mapped_column(Text)
    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at_column()


class Company(Base):
    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(Text)  # as first seen, for display
    # Lower-cased, punctuation and suffixes ("Inc", "GmbH") stripped: the dedup key.
    normalized_name: Mapped[str] = mapped_column(Text, unique=True)
    website: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="RESTRICT"))
    external_id: Mapped[str] = mapped_column(Text)  # the source's own ID for this posting
    company_id: Mapped[int | None] = mapped_column(ForeignKey("companies.id", ondelete="SET NULL"))

    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    location: Mapped[str | None] = mapped_column(Text)
    remote_type: Mapped[str | None] = mapped_column(Text)
    employment_type: Mapped[str | None] = mapped_column(Text)
    seniority: Mapped[str | None] = mapped_column(Text)

    # Annual salary in whole currency units; NULL when the posting doesn't say.
    salary_min: Mapped[int | None] = mapped_column(Integer)
    salary_max: Mapped[int | None] = mapped_column(Integer)
    currency: Mapped[str | None] = mapped_column(String(3))  # ISO 4217, e.g. "EUR"
    # Salary as the posting wrote it ("$85k - $155k"), for display and for the LLM.
    salary_text: Mapped[str | None] = mapped_column(Text)

    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    url: Mapped[str] = mapped_column(Text)  # link back to the original posting

    # sha256 hex of the fields we embed/extract from. If it hasn't changed,
    # we skip re-embedding and re-extraction (Phase 2).
    content_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(Text, server_default="active")

    # The normalised source record (a RawJob as JSON). Final column values are
    # derived from it + LLM extraction + rules, so extraction can be re-run
    # without re-fetching from the source (see ingest/enrich.py).
    source_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    # The content_hash that LLM extraction was last applied to. When it differs
    # from content_hash, the job still needs (re-)extraction. A work queue that
    # is just a query: a crashed sync picks up where it left off.
    extraction_hash: Mapped[str | None] = mapped_column(String(64))
    # Set when this posting is the same job as another one (usually on another
    # source). Search and recommendations show only rows where this is NULL.
    duplicate_of_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))

    # Full-text search document, maintained by Postgres itself (a STORED
    # generated column), so it can never drift from title/description.
    # Title words get weight 'A' so a title match ranks above a body match.
    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', coalesce(title, '')), 'A') || "
            "setweight(to_tsvector('english', coalesce(description, '')), 'B')",
            persisted=True,
        ),
    )

    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime] = updated_at_column()

    __table_args__ = (
        # Upsert key: the same posting from the same source is one row.
        UniqueConstraint("source_id", "external_id"),
        one_of("status", JOB_STATUSES),
        one_of("remote_type", REMOTE_TYPES),
        one_of("employment_type", EMPLOYMENT_TYPES),
        one_of("seniority", SENIORITIES),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL OR salary_min <= salary_max",
            name="salary_range_valid",
        ),
        # Full-text search: GIN is the index type for "which rows contain these words".
        Index("ix_jobs_search_vector", "search_vector", postgresql_using="gin"),
        # "Newest active jobs" and "posted within N days" filters. Partial index:
        # expired rows (which pile up over time) are not in it, so it stays small.
        Index(
            "ix_jobs_active_posted_at",
            text("posted_at DESC"),
            postgresql_where=text("status = 'active'"),
        ),
        # The expiry sweep: active jobs whose expires_at has passed.
        Index(
            "ix_jobs_active_expires_at",
            "expires_at",
            postgresql_where=text("status = 'active' AND expires_at IS NOT NULL"),
        ),
        # Foreign keys are not indexed automatically in Postgres.
        Index("ix_jobs_company_id", "company_id"),
    )


class Skill(Base):
    """Canonical skill vocabulary, e.g. name='postgresql', aliases={'postgres','psql'}."""

    __tablename__ = "skills"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)  # canonical, lower-case
    aliases: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")

    __table_args__ = (
        # Lets "WHERE aliases @> ARRAY['postgres']" (alias lookup) use an index.
        Index("ix_skills_aliases", "aliases", postgresql_using="gin"),
    )


class JobSkill(Base):
    """Many-to-many: which skills a job asks for, and whether each is required."""

    __tablename__ = "job_skills"

    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    skill_id: Mapped[int] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    required: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))

    # The PK (job_id, skill_id) already serves "skills of job X".
    # This one serves "jobs needing skill X" and the skill-demand report.
    __table_args__ = (Index("ix_job_skills_skill_id", "skill_id"),)


class JobEmbedding(Base):
    """One embedding per (job, model). Kept apart from `jobs` so that:
    - jobs rows stay small for filter scans (a 384-float vector is ~1.5 KB),
    - a new embedding model can be backfilled next to the old one.
    """

    __tablename__ = "job_embeddings"

    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    model_name: Mapped[str] = mapped_column(Text, primary_key=True)
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIM))
    # The jobs.content_hash this vector was computed from. If they differ,
    # the job text changed and the embedding is stale.
    content_hash: Mapped[str] = mapped_column(String(64))
    embedded_at: Mapped[datetime] = created_at_column()

    __table_args__ = (
        # Approximate nearest-neighbour index. cosine ops because we search by
        # cosine distance (`<=>`). m / ef_construction are pgvector's defaults,
        # written out so they're visible and tunable.
        Index(
            "ix_job_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class ExtractionCache(Base):
    """LLM extraction results, keyed by a hash of exactly what the LLM was sent.

    Keyed by the input text, not job id: the same text seen again (a re-sync,
    the same posting on another source, a rebuilt jobs table) costs nothing.
    """

    __tablename__ = "extraction_cache"

    input_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    prompt_version: Mapped[str] = mapped_column(Text, primary_key=True)
    model: Mapped[str] = mapped_column(Text)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6))
    created_at: Mapped[datetime] = created_at_column()


INGEST_RUN_STATUSES = ("running", "succeeded", "failed", "skipped")


class IngestRun(Base):
    """One sync of one source, with its metrics. Feeds the sync-health dashboard.

    Metrics are real columns (not a JSON blob) so they can be summed,
    charted and alerted on with plain SQL.
    """

    __tablename__ = "ingest_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    complete_listing: Mapped[bool | None] = mapped_column(Boolean)

    fetched: Mapped[int] = mapped_column(Integer, server_default="0")
    new: Mapped[int] = mapped_column(Integer, server_default="0")
    updated: Mapped[int] = mapped_column(Integer, server_default="0")
    unchanged: Mapped[int] = mapped_column(Integer, server_default="0")
    expired: Mapped[int] = mapped_column(Integer, server_default="0")
    duplicates: Mapped[int] = mapped_column(Integer, server_default="0")
    extracted: Mapped[int] = mapped_column(Integer, server_default="0")
    extraction_cache_hits: Mapped[int] = mapped_column(Integer, server_default="0")
    embedded: Mapped[int] = mapped_column(Integer, server_default="0")
    failed: Mapped[int] = mapped_column(Integer, server_default="0")
    input_tokens: Mapped[int] = mapped_column(Integer, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, server_default="0")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), server_default="0")
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        one_of("status", INGEST_RUN_STATUSES),
        # "Latest runs per source" for the dashboard and the min-interval check.
        Index("ix_ingest_runs_source_id_started_at", "source_id", text("started_at DESC")),
    )


# --- Users side -------------------------------------------------------------------


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(Text)
    password_hash: Mapped[str | None] = mapped_column(Text)  # NULL for OAuth-only users
    created_at: Mapped[datetime] = created_at_column()

    __table_args__ = (
        # Case-insensitive uniqueness: Bob@x.com and bob@x.com are the same user.
        Index("uq_users_email_lower", text("lower(email)"), unique=True),
    )


class UserProfile(Base):
    """One per user. Raw parsed resume as JSONB, plus the fields we filter
    and rank on pulled out into real columns."""

    __tablename__ = "user_profiles"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    # Full LLM-parsed resume (validated CandidateProfile, Phase 4). Kept for
    # display and re-processing; never queried by key in hot paths.
    resume_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    target_titles: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    years_experience: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    locations: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    remote_preference: Mapped[str | None] = mapped_column(Text)
    salary_floor: Mapped[int | None] = mapped_column(Integer)
    salary_currency: Mapped[str | None] = mapped_column(String(3))
    # Words the user never wants to see ("fintech", "gambling"), set through the
    # agent or settings. Search and recommendations drop jobs mentioning them.
    excluded_keywords: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    updated_at: Mapped[datetime] = updated_at_column()

    __table_args__ = (
        one_of("remote_preference", REMOTE_TYPES),
        CheckConstraint("years_experience >= 0", name="years_experience_non_negative"),
    )


class UserSkill(Base):
    __tablename__ = "user_skills"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[int] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    level: Mapped[str | None] = mapped_column(Text)
    years: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))

    __table_args__ = (one_of("level", SKILL_LEVELS),)


class Interaction(Base):
    """Implicit feedback: the training signal for personalisation (Phase 4).

    Append-only event log: a user can view a job many times, so there is no
    unique constraint on (user_id, job_id, type).
    """

    __tablename__ = "interactions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    type: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()

    __table_args__ = (
        one_of("type", INTERACTION_TYPES),
        # "This user's recent activity" (personalisation, saved jobs page).
        Index("ix_interactions_user_id_created_at", "user_id", text("created_at DESC")),
        # Per-job counts (popularity, click-through rate).
        Index("ix_interactions_job_id_type", "job_id", "type"),
    )


# --- Agent ------------------------------------------------------------------------


class AgentSession(Base):
    __tablename__ = "agent_sessions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str | None] = mapped_column(Text)
    # Rolling summary of older messages, so the prompt stays short (Phase 5).
    summary: Mapped[str | None] = mapped_column(Text)
    # The last agent_messages.id folded into `summary`. Messages after it are
    # sent to the model verbatim; messages up to it only via the summary.
    summarized_until_id: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime] = updated_at_column()

    __table_args__ = (Index("ix_agent_sessions_user_id", "user_id"),)


class AgentMessage(Base):
    """Every message in a session, including tool calls and their results.
    This doubles as the trace shown in the UI."""

    __tablename__ = "agent_messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(Text)
    content: Mapped[str | None] = mapped_column(Text)
    # For assistant tool calls: [{"name": ..., "arguments": {...}, "id": ...}].
    # For role='tool': the call id this message answers, plus timing/errors.
    tool_calls: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSONB)
    tool_call_id: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = created_at_column()

    __table_args__ = (
        one_of("role", MESSAGE_ROLES),
        # Load a conversation in order: WHERE session_id = ? ORDER BY id.
        Index("ix_agent_messages_session_id_id", "session_id", "id"),
    )


class AgentMemory(Base):
    """Long-term memory, e.g. kind='preference', content='No fintech companies'."""

    __tablename__ = "agent_memories"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBEDDING_DIM))
    created_at: Mapped[datetime] = created_at_column()
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        one_of("kind", MEMORY_KINDS),
        # No vector index here on purpose: retrieval always filters to one user,
        # who has at most a few hundred memories, so an exact scan is fast and
        # exact. An HNSW index would search across all users and then filter.
        Index("ix_agent_memories_user_id", "user_id"),
    )


# --- Logging and feedback ---------------------------------------------------------


class QueryLog(Base):
    """Every search, for analytics and for building eval sets from real queries."""

    __tablename__ = "query_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    # Nullable: anonymous searches. SET NULL keeps the anonymised row when
    # a user deletes their account.
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    query: Mapped[str] = mapped_column(Text)
    filters: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    mode: Mapped[str | None] = mapped_column(Text)  # fulltext | vector | hybrid | hybrid_rerank
    # Ordered result list as returned. An array, not a join table: it is
    # written once, read whole, and never joined against in hot paths.
    result_ids: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), server_default="{}")
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = created_at_column()

    __table_args__ = (Index("ix_query_log_created_at", "created_at"),)


class Feedback(Base):
    """Explicit thumbs up/down on a job recommendation or an agent message."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    message_id: Mapped[int | None] = mapped_column(
        ForeignKey("agent_messages.id", ondelete="CASCADE")
    )
    rating: Mapped[int] = mapped_column(SmallInteger)  # -1 = thumbs down, 1 = thumbs up
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()

    __table_args__ = (
        CheckConstraint("rating IN (-1, 1)", name="rating_allowed"),
        # Exactly one target: either a job or a message, never both or neither.
        CheckConstraint("num_nonnulls(job_id, message_id) = 1", name="exactly_one_target"),
        Index("ix_feedback_user_id", "user_id"),
    )

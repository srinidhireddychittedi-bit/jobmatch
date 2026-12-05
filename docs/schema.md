# Database schema

PostgreSQL 17 with the pgvector extension. The schema is defined in
[`src/jobmatch/db/models.py`](../src/jobmatch/db/models.py) and created by the
Alembic migration in `src/jobmatch/db/migrations/versions/`. A test
(`test_migrations_match_models`) fails if the two ever disagree.

```mermaid
erDiagram
    sources ||--o{ jobs : publishes
    companies |o--o{ jobs : posts
    jobs ||--o{ job_skills : requires
    skills ||--o{ job_skills : ""
    jobs ||--o{ job_embeddings : "embedded as"
    users ||--o| user_profiles : has
    users ||--o{ user_skills : has
    skills ||--o{ user_skills : ""
    users ||--o{ interactions : makes
    jobs ||--o{ interactions : receives
    users ||--o{ agent_sessions : chats
    agent_sessions ||--o{ agent_messages : contains
    users ||--o{ agent_memories : remembers
    users |o--o{ query_log : searches
    users ||--o{ feedback : gives
    jobs |o--o{ feedback : about
    agent_messages |o--o{ feedback : about
```

## Conventions (and why)

| Choice | Why |
|---|---|
| `BIGINT` auto-increment primary keys | Small, fast to join and index, ordered by insert time. 64-bit so they never run out. UUIDs would hide row counts in URLs, but authorisation checks are what protect data, not unguessable IDs. |
| `TIMESTAMPTZ` everywhere, default `now()` | Stores an absolute instant. Plain `TIMESTAMP` silently drops the timezone, a classic bug with job boards in different countries. |
| "Enums" as `TEXT` + `CHECK (x IN (...))` | Postgres `ENUM` types are awkward to change (no removing values, and older versions can't add values inside a transaction). A CHECK constraint is changed with one ordinary migration. Allowed values live in one Python tuple (`REMOTE_TYPES` etc.) shared by the model and, later, the Pydantic schemas. |
| Named constraints (naming convention on `Base.metadata`) | Every constraint has a predictable name like `ck_jobs_salary_range_valid`, so error messages are readable and later migrations can drop or alter constraints by name. |
| Foreign keys get explicit `ON DELETE` | `CASCADE` for data owned by a user or a job (deleting a user deletes their interactions, which the "delete my data" endpoint relies on). `RESTRICT` for `jobs.source_id`, so a source with jobs can't be deleted by accident. `SET NULL` where a log row should survive in anonymised form (`query_log.user_id`). |
| Foreign keys are indexed by hand where we query by them | Postgres indexes the referenced side (the primary key) but not the referencing column. |

## Tables

### `sources`
One row per job board or API. `terms_url` and `attribution` record what we
agreed to and how we must credit the source. Every job links back here, so
attribution can be shown next to any job. `last_synced_at` feeds the sync-health dashboard.

### `companies`
`normalized_name` (lower-case, punctuation and legal suffixes such as
"Inc." or "GmbH" stripped) is `UNIQUE`. It is the key that makes "Acme Inc."
on one board and "ACME" on another the same company, which job deduplication
depends on. `name` keeps the original spelling for display.

### `jobs`
The central table.

- **`UNIQUE (source_id, external_id)`**: the idempotency key for ingestion.
  Syncing the same feed twice upserts (`INSERT ... ON CONFLICT DO UPDATE`)
  instead of creating duplicates. It's scoped per source because two boards
  can both use an id like `"123"`.
- **`content_hash`** (SHA-256 of the text we embed and extract from): if a
  re-fetched job has the same hash, we skip re-embedding and LLM extraction.
  This is the main cost control for a constantly changing index.
- **`status`** `active | expired` instead of deleting: users' saved jobs and
  interactions still point to real rows, and evals stay reproducible.
- **Salary** as `salary_min`, `salary_max` (annual, whole units) + `currency`.
  A `CHECK` keeps the range valid. Integers, not floats, because money
  shouldn't have rounding error. Both nullable, since most postings don't say.
- **`search_vector`** is a `GENERATED ALWAYS AS (...) STORED` `tsvector`:
  Postgres recomputes it whenever `title` or `description` changes, so it can
  never be out of date, and no application code maintains it. Title words get
  weight `A` and description words weight `B`, so `ts_rank` ranks a title match above
  a description match (there's a test for this).
- `seniority`, `remote_type`, `employment_type` are nullable: unknown is
  better than a wrong guess. LLM extraction (Phase 2) fills them in.

### `skills` and `job_skills`
A normalised skill vocabulary. `skills.name` is the canonical form
(`postgresql`), and `aliases TEXT[]` holds other spellings (`postgres`, `psql`).
Extraction maps raw skill mentions to canonical skills by name or alias, so
"Postgres" and "PostgreSQL" count as one skill in reports and in matching.

`job_skills` is a many-to-many link table with a composite primary key
`(job_id, skill_id)` (a job can't list the same skill twice) and a
`required` flag (required vs nice-to-have matters for skill-gap analysis).

**Why a join table and not a `TEXT[]` of skills on `jobs`?** The questions we
ask are about skills across jobs ("top skills this week", "skills I'm
missing"). With a join table these are ordinary indexed joins and `GROUP BY`s,
a skill is renamed in one place, and the `required` flag has a home.

### `job_embeddings`
`(job_id, model_name)` primary key, `embedding vector(384)`, plus the
`content_hash` the embedding was computed from.

- **Separate from `jobs`** so that filter scans on `jobs` don't drag 1.5 KB
  vectors through memory, and so a new embedding model can be backfilled
  next to the old one and compared in evals before switching.
- **`content_hash` here too**: `job_embeddings.content_hash <> jobs.content_hash`
  means "this embedding is stale". That's how the sync knows what to re-embed.
- **HNSW index** with `vector_cosine_ops`: approximate nearest-neighbour search
  using cosine distance (the `<=>` operator), which suits normalised sentence
  embeddings. HNSW over IVFFlat because it doesn't need training on existing
  data (IVFFlat builds its lists from the rows present at index time, which
  is a poor fit for an index that changes every day) and has a better
  speed/recall trade-off, at the cost of slower builds and more memory.
  `m=16, ef_construction=64` are pgvector's defaults, written out so they can be tuned.
- **Trade-off:** a `vector(N)` column has a fixed size. A model with a
  different size (e.g. 768) needs a new column or table, not just new rows.

### `users`, `user_profiles`, `user_skills`
- `users` holds identity only. Email uniqueness is enforced with a **unique
  index on `lower(email)`**, so `Ada@x.com` and `ada@x.com` can't both register.
- `user_profiles` is 1:1 with users (its primary key *is* `user_id`). It stores the LLM-parsed
  resume as `JSONB` (the full, nested, evolving structure, used for display
  and re-processing) **plus** the fields we filter and rank on as real
  columns: `target_titles`, `years_experience`, `locations`,
  `remote_preference`, `salary_floor`. **Why both?** Real columns get type checks,
  constraints and plain SQL. JSONB keeps everything else without a
  migration each time the resume schema grows.
- `user_skills` mirrors `job_skills` (same `skills` table), which makes
  "skills the job needs that the user lacks" a simple anti-join.

### `interactions`
An append-only event log of `view | save | apply | dismiss`. There's no unique
constraint, because viewing a job twice is two events. This is the training signal
for personalisation (Phase 4) and the source of click-through metrics.
Indexed on `(user_id, created_at DESC)` for "this user's recent activity" and
`(job_id, type)` for per-job counts.

### `agent_sessions`, `agent_messages`, `agent_memories`
- `agent_messages` stores **every** message, including the assistant's tool calls
  (`tool_calls JSONB`) and tool results (`role='tool'`, `tool_call_id`),
  with model, token counts and latency. That's the full trace shown in the UI
  and the data for cost tracking. Indexed on `(session_id, id)` to load a
  conversation in order.
- `agent_sessions.summary` holds the rolling summary of older messages
  (short-term memory) so prompts stay small.
- `agent_memories` is long-term memory (`preference` / `fact`) with an
  embedding for relevance retrieval. **No vector index here on purpose:**
  retrieval always filters to one user first (`WHERE user_id = ?`, indexed),
  who has at most a few hundred memories, so an exact distance sort over
  those rows is fast *and* exact. An HNSW index would search all users'
  memories and then filter, which is slower and can return too few results.

### `query_log` and `feedback`
- `query_log` records every search: text, structured `filters JSONB`, mode,
  ordered `result_ids BIGINT[]` and latency. Results are an array, not a join table,
  because they are written once and always read whole. Real queries from this
  table seed the search-relevance eval set (Phase 7).
- `feedback` is an explicit thumbs up/down (`rating IN (-1, 1)`) on either a job or an
  agent message. `CHECK (num_nonnulls(job_id, message_id) = 1)` enforces
  *exactly one* target in the database, not just in application code.

### Added for ingestion (Phase 2, second migration)
- `jobs.source_payload JSONB`: the normalised source record. Final column
  values are derived from it, so extraction can be re-run without re-fetching.
- `jobs.extraction_hash`: the `content_hash` extraction was last applied to.
  `extraction_hash <> content_hash` means "needs extraction": a work queue
  that is just a query.
- `jobs.duplicate_of_id` (self-referencing FK, `ON DELETE SET NULL`): marks a
  posting as the same job as another. Search shows only rows where it is NULL.
- `jobs.salary_text`: salary as written, for display and for the LLM.
- `extraction_cache (input_hash, prompt_version)` primary key: LLM results
  keyed by a hash of the exact input, not by job. The same text on another
  source or after a re-sync costs nothing.
- `ingest_runs`: one row per source per sync, with metrics as real columns
  (not JSON) so the dashboard can sum and chart them with plain SQL.
  Indexed on `(source_id, started_at DESC)`.

## Indexes and the queries they serve

| Index | Serves |
|---|---|
| `uq_jobs_source_id_external_id` (unique) | Ingestion upsert `ON CONFLICT (source_id, external_id)` |
| `ix_jobs_search_vector` (GIN) | Full-text search `search_vector @@ websearch_to_tsquery(...)` |
| `ix_jobs_active_posted_at` (partial: `WHERE status='active'`, `posted_at DESC`) | "Newest jobs", "posted within N days", top-skills report. Partial, so expired jobs (which pile up forever) don't bloat it |
| `ix_jobs_active_expires_at` (partial) | The expiry sweep |
| `ix_jobs_company_id` | Joins to companies, the dedup self-join |
| `ix_job_embeddings_embedding_hnsw` (HNSW, cosine) | Vector search `ORDER BY embedding <=> :query LIMIT k` |
| `ix_skills_aliases` (GIN) | Alias lookup `aliases @> ARRAY['postgres']` |
| `ix_job_skills_skill_id` | "Jobs needing skill X", skill-demand reports (the primary key covers the other direction) |
| `uq_users_email_lower` (unique, expression) | Login lookup and case-insensitive uniqueness |
| `ix_interactions_user_id_created_at`, `ix_interactions_job_id_type` | Personalisation, saved jobs, click-through |
| `ix_agent_messages_session_id_id` | Loading a conversation in order |
| `ix_query_log_created_at` | Time-range analytics |

**Deliberately not indexed:** `remote_type`, `seniority`, `employment_type`
on their own. With 3–6 values each, an index on one of them alone matches a
big share of the table, and Postgres would rather scan. These filters are
applied on top of a selective index (recency, full-text or vector) instead.
If real query logs show a hot combination, a composite or partial index is a
one-line migration.

All the indexes above were checked with `EXPLAIN` (with sequential scans
disabled, since the tables are empty) to confirm Postgres can use them. Plans
on real data volumes will be checked after Phase 2 loads real jobs.

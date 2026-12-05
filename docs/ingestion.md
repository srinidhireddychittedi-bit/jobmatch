# Ingestion: keeping a constantly changing jobs index fresh

Code: [`src/jobmatch/ingest/`](../src/jobmatch/ingest/). Run with:

```bash
uv run python -m jobmatch.ingest seed-skills     # once, and after editing the vocabulary
uv run python -m jobmatch.ingest sync            # every source that is due
uv run python -m jobmatch.ingest sync --source jobicy --force --no-llm
```

## Sources, and why these three

Each source's API documentation and terms were checked on 2026-12-05 before
writing its connector. All three offer a free public JSON API meant for
re-display, and every job keeps its source URL and attribution
(`sources.attribution`, `jobs.url`).

| Source | What it adds | Conditions we follow | Min interval |
|---|---|---|---|
| [Remotive](https://github.com/remotive-com/remote-jobs-api) | Remote jobs worldwide, free-text salaries | Max ~4 fetches/day. Link back to the Remotive URL **and** name Remotive. Don't pass jobs on to other job sites. **Don't require sign-up to see the listings.** | 6 h |
| [Arbeitnow](https://www.arbeitnow.com/blog/job-board-api) | Europe/Germany, on-site and remote, multilingual | "Please do not abuse"; link back; non-commercial (commercial use needs an agreement) | 3 h |
| [Jobicy](https://github.com/Jobicy/remote-jobs-api) | Remote jobs, structured salary and seniority for some postings | Credit Jobicy with a direct link; "Apply" must go to the original URL; at most hourly | 1 h |

**Considered and not used:** the HN "Who is hiring" threads (via Algolia).
Their terms page couldn't be verified (HN's legal page returned 404, and the
Algolia API's limits and terms weren't documented on its page), and the
posts are personal comments that often include individuals' email
addresses. That's a privacy problem for a public demo.

**Product consequence:** because of Remotive's terms, job search and job
pages must work without signing in (Phase 6). Sign-in is only for personal
features (saved jobs, recommendations, the agent).

## The sync, step by step

`sync_source()` in [`sync.py`](../src/jobmatch/ingest/sync.py):

1. **Respect the interval.** Skip a source synced more recently than its
   `min_sync_interval`, however often the scheduler fires. The run is recorded as `skipped`.
2. **Fetch** with retries ([`http.py`](../src/jobmatch/ingest/http.py)):
   network errors, 429 and 5xx are retried with exponential backoff
   (honouring `Retry-After`); other 4xx errors are not. Each connector reports
   whether it fetched the **complete** listing or stopped at its page cap.
3. **Upsert** by `(source_id, external_id)`. `content_hash` (SHA-256 of the
   normalised source record) sorts each posting into new / changed /
   unchanged. Unchanged postings cost nothing. Each posting is written inside
   its own savepoint, so one malformed posting is counted as `failed` and
   skipped without aborting the sync.
4. **Expire missing jobs**, but only when the fetch was complete *and*
   returned at least 50% of the jobs we hold as active for that source. A
   failed or half-empty API response must never look like "every job was
   removed". Jobs are marked `expired`, never deleted.
5. **LLM extraction** for jobs whose `extraction_hash` ≠ `content_hash`
   (newest first, capped per run to bound cost).
6. **Embed** jobs whose embedding is missing or was computed from older
   content (`job_embeddings.content_hash` ≠ `jobs.content_hash`).
7. **Deduplicate** new or changed jobs against other sources.

After all sources: expire jobs past `expires_at` or older than 60 days
(the tested [`expire_stale_jobs.sql`](../src/jobmatch/db/sql/expire_stale_jobs.sql)),
and un-mark duplicates whose original has expired, so they show again.

**Work queues are queries.** Steps 5 and 6 find their work by comparing
hashes in the database, not from memory. Work is committed in small
batches, so if a sync crashes, the next run picks up exactly what's left.
The same comparison is what makes the sync **idempotent**: a second run with
identical data makes no LLM calls and no embedding calls (tested).

## LLM extraction

[`extraction.py`](../src/jobmatch/ingest/extraction.py) and [`llm/structured.py`](../src/jobmatch/llm/structured.py):

- **Schema:** `JobExtraction` (Pydantic): required / nice-to-have skills,
  seniority, remote type, employment type, salary min/max/currency/period.
  Sent to Groq as a strict JSON Schema (`response_format: json_schema`,
  `strict: true`; model `openai/gpt-oss-20b`, the cheapest Groq model with
  strict mode), then **validated again** with Pydantic, which also checks
  rules the schema can't express (e.g. a 3-letter currency code).
- **One retry:** if validation fails, the model sees its own output and
  the validation errors once. If it still fails, the job is kept without
  extraction, counted as `failed`, and retried on the next run.
- **Cache:** keyed by a hash of the exact LLM input plus `PROMPT_VERSION`.
  The same text is never paid for twice, even when the same posting appears
  on another source (tested). Bumping `PROMPT_VERSION` invalidates old results on purpose.
- **Prompt injection:** postings are third-party text. The system prompt
  says the posting is data, and the posting is sent as a JSON string
  value, never mixed into the instructions (tested).
- **Graceful without an LLM:** with no API key (or `--no-llm`) jobs are still
  stored, embedded and searchable. Source fields, title rules and source
  tags still apply.

**Which value wins** ([`enrich.py`](../src/jobmatch/ingest/enrich.py)):
the source's structured fields beat the LLM, and the LLM beats keyword rules.
The final row is a pure function of (source record, extraction), and the
source record is kept in `jobs.source_payload`, so extraction can be
re-run later without re-fetching anything.

**Skills** are mapped to the canonical vocabulary in
[`skills_vocabulary.json`](../src/jobmatch/ingest/skills_vocabulary.json)
by name or alias ("Postgres" → `postgresql`). Unknown mentions are dropped
rather than added. The LLM and source tags produce a lot of noise, and an
uncurated vocabulary would ruin skill reports and matching.

## Deduplication

The same company is required. Then either the normalised titles are equal
("Sr. Data Engineer (m/w/d)" = "Senior Data Engineer"), or the embeddings'
cosine similarity is ≥ 0.95. The location must match too, unless both
postings are remote, since remote boards describe locations too
differently to compare. The newer row points at the older one with
`duplicate_of_id`, and search shows only rows where it is NULL.

The 0.95 threshold is a starting guess. **Not measured yet**: it will be
tuned on labelled duplicate pairs in Phase 7.

## Metrics

Every run writes a row to `ingest_runs`: status, fetched, new, updated,
unchanged, expired, duplicates, extracted, extraction cache hits, embedded,
failed, input/output tokens and estimated cost (prices in
[`llm/pricing.py`](../src/jobmatch/llm/pricing.py)). The same numbers are
logged as one JSON line per run. The admin dashboard (Phase 8) reads this table.

## Scheduling

The sync is a plain CLI command run on a schedule (cron locally, the
host's cron-job feature in production), not an in-process scheduler like
APScheduler. A cron'd command has no long-running process to babysit, a
crash affects one run only, and each source's minimum interval is
enforced in code whatever the schedule. Hourly is a sensible schedule: every
source then syncs as often as its terms allow, and no more. The command
exits with code 1 if any source failed, so the scheduler can alert.

## Tests (no network, no real LLM)

- Connectors: fixtures with the real response structure (recorded
  2026-12-05) but made-up content, served by `httpx.MockTransport`.
- The sync: real Postgres, with fake sources, a scripted fake LLM and a
  deterministic fake embedder ([`tests/fakes.py`](../tests/fakes.py)).
  Covers idempotency, change detection, all expiry rules and guards,
  fetch failures, bad postings, extraction failure and retry, the cache,
  the cost cap, the minimum interval, and deduplication.

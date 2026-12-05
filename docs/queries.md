# Hand-written SQL

Six queries for real questions this product needs to answer. Each one lives in
[`src/jobmatch/db/sql/`](../src/jobmatch/db/sql/) and is run with
`jobmatch.db.queries.run_query(session, name, **params)`.

Every query is tested against real Postgres with seeded data whose answer
was worked out by hand ([`tests/test_queries.py`](../tests/test_queries.py)),
and a test checks that the SQL below is exactly the SQL in those files.

Parameters (`:now`, `:user_id`, ...) are always bound by the driver, never
pasted into the SQL string, so user input can't inject SQL.

## 1. Top skills in demand this week

`top_skills_this_week.sql`. Product use: the admin dashboard and a "trending skills" panel.

```sql
-- Which skills are most in demand among active jobs posted in the last 7 days?
SELECT
    s.name                               AS skill,
    COUNT(*)                             AS jobs,
    COUNT(*) FILTER (WHERE js.required)  AS required_in
FROM job_skills AS js
JOIN jobs   AS j ON j.id = js.job_id
JOIN skills AS s ON s.id = js.skill_id
WHERE j.status = 'active'
  AND j.posted_at >= :now - INTERVAL '7 days'
GROUP BY s.name
ORDER BY jobs DESC, s.name
LIMIT :limit;
```

**How it works**

- `COUNT(*) FILTER (WHERE js.required)` counts two things in one pass: all
  mentions, and only the required ones. Without `FILTER` this would need a
  `SUM(CASE WHEN ... THEN 1 ELSE 0 END)` or a second query.
- `:now` is a parameter, not `now()`, so tests can pin the clock and get the
  same answer every run.
- Index: `ix_jobs_active_posted_at` (partial on `status = 'active'`) finds the
  recent active jobs, then `job_skills` is joined through its primary key.
- `ORDER BY jobs DESC, s.name`: the tie-breaker makes the order stable, which
  tests and pagination both need.

## 2. A user's apply rate by job type

`apply_rate_by_remote_type.sql`. Product use: personalisation features (does this user actually apply to remote jobs?) and the admin funnel.

```sql
-- For one user: of the distinct jobs they viewed, what share did they apply to,
-- split by remote type?
SELECT
    COALESCE(j.remote_type, 'unknown')                         AS remote_type,
    COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'view')    AS viewed,
    COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'apply')   AS applied,
    ROUND(
        CAST(COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'apply') AS numeric)
        / NULLIF(COUNT(DISTINCT i.job_id) FILTER (WHERE i.type = 'view'), 0),
        2
    )                                                          AS apply_rate
FROM interactions AS i
JOIN jobs AS j ON j.id = i.job_id
WHERE i.user_id = :user_id
GROUP BY COALESCE(j.remote_type, 'unknown')
ORDER BY viewed DESC, remote_type;
```

**How it works**

- `COUNT(DISTINCT i.job_id)`: interactions is an event log, so viewing the
  same job three times must still count as one viewed job. The test checks this.
- `NULLIF(..., 0)` turns a zero denominator into NULL, so the division gives
  NULL instead of a division-by-zero error.
- `CAST(... AS numeric)` before dividing: integer / integer in SQL is integer
  division (1 / 4 = 0).
- Grouping by `COALESCE(remote_type, 'unknown')` keeps jobs whose type
  wasn't extracted, instead of quietly dropping them.
- Index: `ix_interactions_user_id_created_at` (leading column `user_id`).

## 3. Expire stale jobs

`expire_stale_jobs.sql`. Product use: run by the sync job (Phase 2) so search and recommendations only show live jobs.

```sql
-- Mark active jobs as expired when their expiry date has passed, or, if they
-- have no expiry date, when they were posted more than :max_age_days ago.
-- Safe to run any number of times: already-expired rows are not touched.
UPDATE jobs
SET status = 'expired',
    updated_at = :now
WHERE status = 'active'
  AND (
        expires_at < :now
     OR (expires_at IS NULL AND posted_at < :now - make_interval(days => :max_age_days))
  )
RETURNING id;
```

**How it works**

- An `UPDATE ... RETURNING id`: one statement both changes the rows and
  reports which ones, so the sync can log "expired: N" without a second query.
- **Idempotent:** `WHERE status = 'active'` means a second run finds nothing
  to do (tested). Safe to retry after a crash.
- Two rules: an explicit `expires_at` in the past, or, for sources that
  don't give one, older than `:max_age_days`.
- `make_interval(days => :max_age_days)` builds the interval from a bound
  integer, instead of formatting a string into the SQL.
- Index: the partial `ix_jobs_active_expires_at` and `ix_jobs_active_posted_at`
  both cover only active rows, the only rows this can touch.
- Jobs are marked expired, never deleted: saved jobs and past interactions
  keep pointing at real rows.

## 4. Salary percentiles by seniority

`salary_percentiles_by_seniority.sql`. Product use: "is this offer fair?" context in the UI, and checking salary extraction quality.

```sql
-- Salary distribution (25th / 50th / 75th percentile of the range midpoint)
-- for active jobs in one currency, by seniority level.
SELECT
    j.seniority,
    COUNT(*) AS jobs,
    ROUND(CAST(percentile_cont(0.25) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p25,
    ROUND(CAST(percentile_cont(0.50) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p50,
    ROUND(CAST(percentile_cont(0.75) WITHIN GROUP (ORDER BY (j.salary_min + j.salary_max) / 2.0) AS numeric)) AS p75
FROM jobs AS j
WHERE j.status = 'active'
  AND j.currency = :currency
  AND j.seniority IS NOT NULL
  AND j.salary_min IS NOT NULL
  AND j.salary_max IS NOT NULL
GROUP BY j.seniority
-- Career order, not alphabetical.
ORDER BY array_position(ARRAY['intern', 'junior', 'mid', 'senior', 'lead', 'principal'], j.seniority);
```

**How it works**

- `percentile_cont(p) WITHIN GROUP (ORDER BY x)` is an *ordered-set
  aggregate*: the median (p50) is far more robust than `AVG` to one
  posting with a typo like 1,000,000.
- Each job contributes the midpoint of its range, `(min + max) / 2.0`. The
  `.0` makes it decimal division.
- Filtered to one `:currency`, since averaging EUR and USD together is meaningless.
  Converting currencies is out of scope.
- `ORDER BY array_position(ARRAY[...], seniority)` sorts in career order
  (junior before senior) rather than alphabetically.

## 5. A user's skill gap

`user_skill_gap.sql`. Product use: the "skills to learn" panel. The recommender's per-job skill gap (Phase 4) uses the same anti-join idea.

```sql
-- For one user: which required skills come up most in the jobs they saved or
-- applied to, that are missing from their profile?
WITH liked_jobs AS (
    SELECT DISTINCT job_id
    FROM interactions
    WHERE user_id = :user_id
      AND type IN ('save', 'apply')
)
SELECT
    s.name   AS skill,
    COUNT(*) AS jobs_requiring
FROM liked_jobs AS lj
JOIN job_skills AS js ON js.job_id = lj.job_id AND js.required
JOIN skills     AS s  ON s.id = js.skill_id
WHERE NOT EXISTS (
    SELECT 1
    FROM user_skills AS us
    WHERE us.user_id = :user_id
      AND us.skill_id = js.skill_id
)
GROUP BY s.name
ORDER BY jobs_requiring DESC, s.name
LIMIT :limit;
```

**How it works**

- A CTE (`WITH liked_jobs AS ...`) names the first step: jobs the
  user saved or applied to (`DISTINCT`, so saving and applying to the same job
  counts once).
- `NOT EXISTS (...)` is an **anti-join**: keep skills the user does *not* have.
  It's preferred over `NOT IN (subquery)` because `NOT IN` returns no rows at all if the
  subquery ever yields a NULL.
- Only `required` skills count. Nice-to-haves aren't a gap.
- This is computed from data, never by the LLM. In Phase 4 the LLM only turns
  this list into a readable sentence.

## 6. The same job posted on two sources

`cross_source_duplicates.sql`. Product use: deduplication in the sync job (Phase 2), so users don't see the same job twice.

```sql
-- Active jobs that look like the same posting on two different sources:
-- same company, same title and same location (case-insensitive).
-- Phase 2 adds an embedding-similarity check on top of this exact match.
SELECT
    a.id       AS job_id,
    b.id       AS duplicate_id,
    c.name     AS company,
    a.title,
    a.location
FROM jobs AS a
JOIN jobs AS b
  ON  b.company_id = a.company_id
  AND lower(b.title) = lower(a.title)
  AND COALESCE(lower(b.location), '') = COALESCE(lower(a.location), '')
  AND b.source_id <> a.source_id
  AND b.id > a.id          -- report each pair once, not twice
JOIN companies AS c ON c.id = a.company_id
WHERE a.status = 'active'
  AND b.status = 'active'
ORDER BY a.id, b.id;
```

**How it works**

- A **self-join** of `jobs` with itself on the normalised key: same company
  (via `companies.normalized_name`), same title and same location, compared
  case-insensitively, on *different* sources.
- `b.id > a.id` reports each pair once instead of as (a, b) and (b, a), and
  stops a row from matching itself.
- `COALESCE(lower(location), '')` makes two missing locations equal (in SQL,
  `NULL = NULL` is not true).
- Exact matching is the cheap first pass. Phase 2 adds embedding similarity
  to catch "Sr. Data Engineer" vs "Senior Data Engineer".

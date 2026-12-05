# Search

`POST /search` finds active jobs by text and filters. Code is in
[`src/jobmatch/search/`](../src/jobmatch/search/); the endpoint in
[`api/search.py`](../src/jobmatch/api/search.py) only calls `search.service.search()`.

```bash
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "remote python backend jobs in Europe paying over 60k", "limit": 5}'
```

## The pipeline

```mermaid
flowchart LR
    Q[query text] --> U[query understanding<br/>LLM, or rules if no LLM]
    U -->|search text| FT[full-text<br/>ts_rank, top 100]
    U -->|search text| V[vector<br/>pgvector cosine, top 100]
    U -->|filters| M[merge with explicit filters]
    M --> FT
    M --> V
    FT --> R[Reciprocal Rank Fusion]
    V --> R
    R --> X[optional cross-encoder<br/>rerank top 50]
    X --> L[log to query_log] --> Out[results + scores + attribution]
```

| Step | File | Notes |
|---|---|---|
| Query understanding | `query_understanding.py` | `"remote python backend jobs in Europe paying over 60k"` → text `"python backend"`, filters `remote`, `Europe`, `salary ≥ 60000`. |
| Filters → SQL | `filters.py`, `locations.py` | SQLAlchemy expressions, so every value is a bound parameter. |
| Retrieval | `retrieval.py` | Full-text and vector, each with the filters inside its own SQL. |
| Fusion | `retrieval.reciprocal_rank_fusion` | Uses ranks only, not raw scores. |
| Rerank | `rerank.py` | Off by default (`"rerank": true` to enable). |
| Orchestration and logging | `service.py` | One function, top to bottom. |

## Design decisions

**Hybrid instead of only vectors.** Embeddings capture meaning ("server-side"
≈ "backend"), but they're weak on exact tokens: a framework name, an acronym,
a company. Full-text is the opposite. Running both and fusing them covers both
failure modes. Whether hybrid actually beats each one alone on this data is
what the Phase 7 relevance eval measures. Every mode is exposed (`"mode":
"fulltext" | "vector" | "hybrid"`) so that comparison is a single parameter.

**Reciprocal Rank Fusion instead of a weighted score sum.** `ts_rank` values
and cosine distances are on unrelated scales that change from query to query, so
`0.7 * a + 0.3 * b` would need constant re-tuning. RRF scores each job
`Σ 1 / (60 + rank)` over the lists it appears in. It has no weights to tune,
and a job ranked well by *both* retrievers comes first. `k = 60` is the value from
the original paper and the default in Elasticsearch/OpenSearch.

**Filters inside each retriever, not after fusion.** If we took the top
100 by relevance and filtered afterwards, a selective filter ("remote, senior,
this week") could leave nothing, even though matching jobs exist further down.
`test_filters_are_applied_inside_retrieval_not_after` checks this.

**pgvector with filters.** An HNSW index finds the `ef_search` nearest vectors
first and only then applies `WHERE`. A filter matching 10% of jobs would leave
about 4 of 40 rows. pgvector 0.8 added *iterative index scans*: the index keeps
being scanned until enough rows pass the filter. We set
`hnsw.iterative_scan = relaxed_order` with `SET LOCAL` (this transaction only)
and re-sort by distance, because relaxed order can return rows slightly out
of order ([pgvector docs](https://github.com/pgvector/pgvector#iterative-index-scans)).

**What the query plans showed on the real index (1,206 jobs, 2026-12-05).**
- **Vector search:** Postgres chose an exact sequential scan plus sort, which took about 1 ms. At this size that's the right call: it's exact and fast.
- **When the HNSW index is used:** with sequential scans, hash joins and sorts disabled to force the alternative, the plan becomes `Nested Loop → Index Scan using ix_job_embeddings_embedding_hnsw (Order By) → Index Scan using pk_jobs`, with filters checked on each row. Postgres switches to this plan once the table is big enough, and iterative scans keep it returning enough rows.
- **Full-text search:** uses `ix_jobs_search_vector` (GIN) once sequential scans aren't cheaper.

**`websearch_to_tsquery`.** It accepts what people type into search boxes:
quotes, `-exclude`, `or`. Unlike `to_tsquery`, it never raises a syntax
error. It ANDs plain words, so full-text is precise and the vector side gives recall.

**Query understanding: LLM first, rules as fallback.** The LLM handles phrasing
rules never anticipate ("six figures", "no office"). It uses strict JSON-schema
output validated by the `ParsedQuery` Pydantic model, with one retry. The rule-based
parser covers the common patterns and runs when there's no LLM, the LLM call
fails, or its output is still invalid after the retry, so search never
depends on the LLM. The response says which parser ran (`parsed_by`) and returns
the applied filters, so a UI can show them as removable chips. Filters the
user sets explicitly always override parsed ones, field by field.

**Locations.** Boards write locations inconsistently ("Munich", "Utrecht,
Utrecht, Nederland", "EMEA"). `locations.py` expands what the user typed:
- a country becomes its names plus its big cities
- a region becomes its members ("Europe" includes "EMEA", "London", "Zürich", …)
- a city stays a city

Matching is on whole words in SQL (`~*` with `\m…\M`), so "US" doesn't match
"Russia". Postings marked "Worldwide" or "Anywhere" match every location.

**Salary floor.** Compared with the top of the posted range (`coalesce(salary_max,
salary_min)`): a job paying 50–70k can pay 60k. Only about 1 in 9 jobs states a salary,
so jobs without one stay in by default (`include_unknown_salary`).

**Reranking.** A cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` through
FastEmbed, which is already a dependency) reads the query and each job together. It is
more accurate than comparing two separate embeddings and much slower, so
it only reorders the top 50. It is opt-in until the Phase 7 eval shows whether it helps
on job postings: MS MARCO is web search data, not job ads.

**Query log.** Every search writes a `query_log` row: the raw query, the
applied filters, the search text, which parser ran, the mode, the ordered
result ids and the latency. Real queries from this table seed the relevance eval set
in Phase 7.

## Known limitations

- **Currency isn't converted.** A 60k floor compares 60,000 EUR and 60,000 USD as equal.
- **Gazetteer coverage.** Smaller cities ("Regensburg") only match when searched by name; "Germany" won't find them.
- **"Remote" with no country** (location text "Remote", "Homeoffice") doesn't match a location filter. Combine `remote_types: ["remote"]` with no location to see these jobs.
- **LLM cost.** Query understanding with the LLM costs one LLM call per search. There's no cache yet; a small per-query cache is an easy addition if usage grows.
- **Rule-based parser.** It handles common English phrasings only. Edge cases are pinned in `tests/test_search_units.py`.

## Tests

- `tests/test_search_units.py` (no database): RRF arithmetic and tie-breaks, rerank order, location expansion and whole-word matching, the rule-based parser on sample queries, the LLM path, and fallback on invalid output or an outage.
- `tests/test_search.py` (real Postgres and pgvector, fake embeddings):
  - full-text stemming and title weighting
  - vector search finding a job that shares no words with the query
  - filters applied inside retrieval
  - each filter, with SQL and regex metacharacters handled safely
  - hybrid fusion, the modes and reranking
  - the `query_log` row
  - the HTTP endpoint, including 422s for bad input

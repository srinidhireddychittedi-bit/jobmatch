# jobmatch

An AI job-matching platform. It keeps a constantly refreshed index of real job
postings from public APIs, finds jobs with hybrid semantic search, ranks
personalised recommendations with explanations, and offers a career-assistant
agent that uses tools and remembers your preferences. Every quality claim is
backed by an evaluation run saved in `evals/results/`.

> Status: **Phase 7 (evaluation)**. Features from Phase 8 on are planned, not built yet.

## Skills shown

How each part of the project maps to the target job description.

| Job description asks for | Where it shows up | Phase | Status |
|---|---|---|---|
| Python backends, shipping to production | FastAPI service, settings, JSON logs with request IDs, CI | 0 | done |
| Designing tables and queries for a real system | Normalised Postgres schema ([docs/schema.md](docs/schema.md)), indexes for real query patterns, 6 tested hand-written queries ([docs/queries.md](docs/queries.md)) | 1 | done |
| Large, constantly changing jobs index | Idempotent sync from 3 public job APIs: change detection by content hash, safe expiry, cross-source dedup, per-run metrics ([docs/ingestion.md](docs/ingestion.md)) | 2 | done |
| LLM structured outputs | Strict JSON-schema extraction validated with Pydantic, one retry, cached by input hash, prompt-injection guard | 2 | done |
| Semantic search, embeddings | `POST /search`: hybrid full-text + pgvector retrieval fused with Reciprocal Rank Fusion, filters inside the SQL, optional cross-encoder rerank ([docs/search.md](docs/search.md)) | 3 | done |
| LLM structured outputs | Query understanding: typed query → search text + filters, with a rule-based fallback | 3 | done |
| Retrieval, ranking, personalisation | Recommender: 3 candidate generators (profile vector, skill-overlap SQL, saved-jobs centroid), transparent weighted scoring, per-user weight learning from saves/dismisses, per-company diversity cap, data-computed skill gaps ([docs/recommendations.md](docs/recommendations.md)) | 4 | done |
| LLM structured outputs | Resume (PDF/DOCX) → validated `CandidateProfile`, reviewed by the user before saving; LLM-phrased explanations checked against the facts | 4 | done |
| LLM agents with tools and memory | Career-assistant agent: hand-written tool-calling loop over 9 tools, Pydantic-validated arguments, per-turn tool budget, deterministic prompt-injection gate on write tools, long-term memory with embeddings, rolling conversation summary, full stored trace ([docs/agent.md](docs/agent.md)) | 5 | done |
| APIs, end-to-end product | REST API with Argon2 + JWT auth ([docs/auth.md](docs/auth.md)), server-sent-event chat stream, Next.js UI with job cards and a visible tool trace ([docs/web.md](docs/web.md)) | 6 | done |
| Evaluating and improving LLM output quality | Four eval suites (search, recommendations, extraction, agent) with saved runs; found and fixed two bugs ([docs/evals.md](docs/evals.md)) | 7 | done |
| Docker and cloud deploys, reliability | Docker image, cloud deploy, metrics, retries, fallbacks | 8 | planned |
| A live side project used by real people | Public deployment | 8 | planned |

## Results

Every number here comes from a run saved in `evals/results/` with its commit
hash and date.

**Ingestion** (first real sync, 2026-12-05, commit `032138c`, plus an
extraction backfill at `2ed10d4`):

| Metric | Value | Source |
|---|---|---|
| Jobs fetched from 3 public APIs | 1,215 | [first sync](evals/results/ingestion_20261205_162537_032138c.md) |
| Active jobs indexed and embedded | 1,206 | [after backfill](evals/results/ingestion_20261205_163028_2ed10d4.md) |
| Cross-source duplicates found | 1 | first sync |
| Jobs with LLM extraction | 74 (limited by the LLM's daily token quota; the rest are queued) | after backfill |
| LLM cost of the first sync | $0.0405 for 64 extractions | first sync |
| Output tokens per extraction | ~646 per attempt → 239 after setting `reasoning_effort=low` | after backfill |

**Evals** (2026-12-06; labels written by an AI assistant, small samples; read the limits in [docs/evals.md](docs/evals.md) first):

| Metric | Value | Source |
|---|---|---|
| Search NDCG@10: full-text / vector / hybrid | 0.584 / 0.767 / 0.766 (hybrid vs vector: no measurable difference) | [search eval](evals/results/search_20261206_083954_5350401.md) |
| Recommendations NDCG@10: vector only / recommender cold start / personalised | 0.692 / 0.592 / 0.624 (8 profiles; recommender does not beat plain similarity) | [recs eval](evals/results/recommendations_20261206_084300_bbabfb2.md) |
| Extraction: skill precision / recall (vocabulary skills only) | 0.94 / 0.94 on 17 gold skills | [extraction eval](evals/results/extraction_20261206_084847_54c76dd-dirty.md) |
| Agent scenarios passed | 10 of 11 | [agent eval](evals/results/agent_20261206_085801_17b5321.md) |

Latency of the deployed system and production metrics: not measured yet.

## Run locally

Requirements: [uv](https://docs.astral.sh/uv/), Docker.

```bash
cp .env.example .env
docker compose up -d db          # Postgres 17 + pgvector
uv sync                          # install pinned dependencies
uv run alembic upgrade head      # create the schema
uv run python -m jobmatch.ingest seed-skills
uv run python -m jobmatch.ingest sync   # fetch jobs (respects each source's limits)
uv run uvicorn jobmatch.api.app:app --reload
curl localhost:8000/health       # liveness
curl localhost:8000/ready        # readiness (checks the database)
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "remote python backend jobs in Europe paying over 60k", "limit": 5}'
# Profile and recommendations: see docs/recommendations.md for the full flow
TOKEN=$(curl -s -X POST localhost:8000/auth/signup -H 'content-type: application/json' \
  -d '{"email":"me@example.com","password":"a long passphrase"}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
curl -s -X POST localhost:8000/me/resume -H "Authorization: Bearer $TOKEN" -F 'file=@cv.pdf'   # returns a draft to review
# Agent (needs an LLM configured): see docs/agent.md
curl -s -X POST localhost:8000/me/agent/sessions -H "Authorization: Bearer $TOKEN"
curl -s localhost:8000/me/agent/sessions/1/messages -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"message": "Find remote backend jobs and never show me fintech"}'
```

API docs (OpenAPI) at http://localhost:8000/docs. The web UI is in `web/` (see docs/web.md).

Or run everything in Docker: `docker compose up --build`.

Checks (the same ones CI runs):

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
# Database tests need Postgres running (docker compose up -d db) and this
# variable set (it's in .env.example); without it they are skipped locally.
export JOBMATCH_TEST_DATABASE_URL=postgresql+psycopg://jobmatch:jobmatch@localhost:5432/jobmatch_test
uv run pytest
```

## Repository layout

```
src/jobmatch/
  api/       FastAPI app, middleware, routes
  db/        models, sessions, migrations, SQL     (Phase 1)
  ingest/    source connectors, sync, extraction    (Phase 2)
  search/    hybrid retrieval                       (Phase 3)
  profile/   resume text, CandidateProfile parsing  (Phase 4)
  ranking/   recommendations and personalisation    (Phase 4)
  agent/     career-assistant agent                 (Phase 5)
web/         Next.js UI                             (Phase 6)
  llm/       LLM and embedding interfaces
  evals/     evaluation suites                      (Phase 7)
tests/       unit and integration tests (no real LLM calls)
evals/       eval datasets and saved results
docs/        design notes (schema, queries, deploy)
```

## What I learned

TODO

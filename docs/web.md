# Web UI (Phase 6)

Code: `web/` (Next.js 16, App Router, TypeScript, Tailwind). It talks to the
FastAPI backend over HTTP; it has no server code of its own.

## Run it

```bash
docker compose up -d db
uv run alembic upgrade head
uv run uvicorn jobmatch.api.app:app --reload        # API on :8000
cd web && cp .env.example .env.local && npm install && npm run dev   # UI on :3000
```

Needs Node 20.9 or newer. The backend must allow the UI's origin
(`JOBMATCH_CORS_ORIGINS`, default `http://localhost:3000`).

## Pages

| Page | What it does | API |
|---|---|---|
| `/login` | sign in or create an account | `POST /auth/login`, `/auth/signup` |
| `/` | recommendations with score, reasons, skill gap; save / not interested | `GET /me/recommendations`, `POST /me/interactions` |
| `/search` | natural-language search | `POST /search` |
| `/saved` | saved jobs; removing one is a dismiss | `GET /me/saved` |
| `/profile` | upload PDF/DOCX, review and correct the draft, then save | `POST /me/resume`, `PUT /me/profile` |
| `/chat` | the assistant, streamed, with job cards and an expandable tool trace | `POST /me/agent/sessions/{id}/stream`, `GET /jobs` |
| `/memories` | list, edit, delete what the assistant remembers | `/me/memories` |

## Decisions worth knowing

- **Client-rendered on purpose.** The backend owns authentication with bearer
  tokens, so every page fetches its own data in the browser. The scaffold's
  `cacheComponents` mode (for server-side session reads) is turned off in
  `next.config.ts`. Next 16 docs consulted: `node_modules/next/dist/docs/`.
- **Streaming:** the browser's `EventSource` can only GET and can't send an
  `Authorization` header, so `lib/api.ts` (`streamPost`) reads the SSE body
  with `fetch` and parses `event:` / `data:` blocks itself. Each tool call
  appears as it finishes ("Working… (search_jobs)"), then the reply and its
  job cards. The trace is shown under every reply.
- **Token in `sessionStorage`:** cleared when the tab closes, but readable by
  JavaScript. Mitigations in this code: React escapes all text, posting links
  are only rendered if they are `http(s)` and open with `rel="noopener noreferrer"`.
  httpOnly cookies would be stronger (see `docs/auth.md`, known limits).
- **Source credit:** every job card shows its source's attribution text, as
  each source's terms ask.
- The resume file goes to the API and is parsed there; the UI only ever shows
  the parsed draft for review.

## Checked, and not checked

Checked by hand on 2026-12-06 against the real API and the real LLM: sign-up,
recommendations, streamed chat with a tool call and job cards, memories and
saved pages. CI runs lint, type-check and build for `web/`.
Not checked: resume upload through the browser's file picker (tested only at
the API level), mobile layout, accessibility audit, and any automated browser
tests. All "not measured yet".

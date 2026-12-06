# Profiles and recommendations

Code: [`src/jobmatch/profile/`](../src/jobmatch/profile/) (resume → profile) and
[`src/jobmatch/ranking/`](../src/jobmatch/ranking/) (recommendations). Endpoints are in
[`api/users.py`](../src/jobmatch/api/users.py).

> All routes act on the signed-in user (token from `POST /auth/signup` or `/auth/login`,
> sent as `Authorization: Bearer ...`); see [auth](auth.md).

## Profile: upload → review → save

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/signup -H 'content-type: application/json' \
  -d '{"email":"me@example.com","password":"a long passphrase"}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
curl -s -X POST localhost:8000/me/resume -H "Authorization: Bearer $TOKEN" -F 'file=@cv.pdf'         # draft, nothing saved
curl -s -X PUT  localhost:8000/me/profile -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' -d @reviewed.json
curl -s 'localhost:8000/me/recommendations?limit=10' -H "Authorization: Bearer $TOKEN"
```

1. **Extract text** (`resume_text.py`, using pypdf or python-docx). Uploads are untrusted, so every step has a limit:
   - file size: 5 MB
   - file type: judged by the file's first bytes, not its name
   - unpacked size of a DOCX: 50 MB, against zip bombs
   - page count and content size per page of a PDF (pypdf's docs warn that one huge page can need gigabytes of RAM)
   - text kept: 20k characters

   Scanned images yield no text, and the user is told so.
2. **Parse** into `CandidateProfile` (`parsing.py`). The LLM returns strict JSON-schema output, which Pydantic validates, with one retry. Validators drop implausible values: 99 years of experience, negative salaries, duplicate skills. The resume is sent as a quoted JSON string, and the prompt says to ignore instructions inside it.
   - **Privacy by design:** the schema has no name, email, phone or address fields, and a test pins this.
   - **Without an LLM, or if it fails,** a rule-based parser finds skills from the vocabulary plus the "N years" phrase, and leaves the rest empty for the user to fill in rather than guessing. One- and two-letter names ("go", "c", "r") are skipped because they match ordinary prose ("Go-to-market").
3. **The user reviews and corrects** the draft. Only the corrected version is saved (`PUT /profile`).
4. **Save** (`store.py`), in one transaction:
   - the full JSON goes in `user_profiles.resume_json`
   - filterable fields go in real columns
   - skills map onto the shared vocabulary (`user_skills`); "Postgres" and "PostgreSQL" become one row, keeping the higher level
   - unknown skills stay in the JSON and are listed back to the user

   **The resume file and its text are never stored.**

## Recommendations

```mermaid
flowchart LR
    P[profile] --> E[embed profile text]
    I[interactions] --> S[saved-jobs centroid]
    E --> G1[nearest jobs: profile]
    P --> G2[most shared required skills: SQL]
    S --> G3[nearest jobs: saved centroid]
    G1 & G2 & G3 --> F[6 features per job]
    I --> W[weights: baseline or personalised]
    F & W --> R[weighted score] --> D[max 2 per company] --> X[explanations]
```

### 1. Candidate generation (`candidates.py`)

Three cheap generators, each strong at something different:

| Generator | How | Finds |
|---|---|---|
| profile | pgvector nearest neighbours of the profile embedding (top 200) | similar roles, by meaning |
| skills | `GROUP BY job` over `job_skills` for the user's skills, most *required* skills in common first (top 100) | jobs the user is qualified for even if worded differently |
| saved | nearest neighbours of the **average embedding of saved/applied jobs** (pgvector `avg()`) (top 100) | what the user's behaviour says, not just the resume |

The union (about 200–220 jobs on the real index) goes to scoring. Each job keeps
the list of generators that found it, and the explanation shows it.

Jobs the user already saved, applied to or dismissed are never recommended again. A job's
**latest** decision counts (saved, then dismissed, means dismissed). Views are
ignored: a click on a title is not a decision.

### 2. Baseline scoring (`features.py`, `scoring.py`)

`score = Σ weight × feature`. Each feature is in 0..1 and the weights sum to 1:

| Feature | Weight | Definition |
|---|---|---|
| semantic | 0.35 | cosine(profile, job), rescaled from the measured band 0.55–0.75 to 0–1 |
| skills | 0.25 | share of the job's required skills the user has |
| location | 0.15 | remote fits all; otherwise the job is in one of the user's places (same matching as search) |
| seniority | 0.10 | same level 1, one level apart 0.5, further 0 |
| freshness | 0.10 | halves every 14 days |
| salary | 0.05 | 1 if the top of the range meets the floor, down to 0 at half the floor; never compares across currencies |

- **Missing data scores 0.5 (UNKNOWN).** Most postings state no salary, and most jobs don't have extracted skills yet. A job is neither rewarded nor punished for what its posting didn't say.
- **Why a hand-weighted linear model?** Every point of the score traces to one feature, so the explanation *is* the model. It needs no training data, and there is none yet. It's also the baseline any learned model must beat in Phase 7.
- **Rescaling the semantic feature.** Cosine similarity between a profile and job postings sits in a narrow band. I measured four sample profiles against the real index on 2026-12-05: median about 0.58, top 1% about 0.70, best about 0.79. Used raw, the feature would barely separate jobs.
- **Seniority words are left out of the embedded profile text.** In a spot check with one backend profile, "Senior" dominated similarity: "Senior UX/UI Designer" outranked most senior backend roles, and only 10 of the top 20 were backend-type roles. Without seniority words, 16 were. Seniority is scored once, by its own feature. (This was a spot check, not an eval. The Phase 7 suite measures it properly.)

### 3. Personalisation (`scoring.personalise`)

This is a per-user weight adjustment, transparent like the baseline:

- **Gap per feature.** `gap = mean(feature over liked jobs) − mean(feature over dismissed jobs)`. With no dismissals, the candidate pool stands in for "an average job" (and the same applies when there are no likes).
- **Weight update.** Each weight is multiplied by `exp(2 × confidence × gap)`, clipped to ×3 in either direction, then all weights are renormalised. A user who saves jobs they're qualified for and dismisses ones they aren't gets a larger skills weight.
- **Shrinkage.** `confidence = n / (n + 10)` for n interactions, so 3 clicks move the weights only 23% as far as the evidence suggests, and 30 clicks move them 75% as far. With fewer than 3 interactions, the baseline is used.
- **Affinity.** Once the user has saved jobs, "similarity to the saved-jobs centroid" gets a fixed 15% of the weight.
- **Comparing with the baseline.** `?personalised=false` returns the baseline ranking for the same user, and the response always includes the weights used and each weight's multiplier.

**Learning-to-rank (LightGBM LambdaRank) is not built yet, on purpose.** It needs many
labelled interactions to train and, above all, to evaluate fairly. This project has none yet.
Phase 7 builds the evaluation (held-out interactions, NDCG@10) that the baseline,
the per-user adjustment and any learned model will be compared on.

### 4. Diversity (`scoring.cap_per_company`)

There are at most 2 jobs per company in the results (`?company_cap=`). In the real index, one
employer had 51 active postings and five others had 22–40 each, so without a cap a profile
match on one of them fills the page. If the cap leaves empty slots, the skipped jobs fill them.

MMR (trading relevance against similarity to already-picked results) is the
general alternative. The cap fixes the actual problem and is obvious to explain.

### 5. Explanations (`explain.py`)

Each result carries:
- `contributions` (weight × feature, which sum exactly to `score`)
- the raw `features`
- `explanation`:
  - `matched_skills` (required first)
  - `missing_skills` (required skills the user lacks: the skill gap, computed from data)
  - `reasons` (the strongest contributions as sentences, best first)
  - `concerns` (what pulled the score down)
  - `found_by` (which generators found the job)

`GET /me/recommendations/{job_id}/summary` returns a two-sentence "why
this job?" text. **The LLM only phrases facts it is given.** The reply is checked: if it
names any vocabulary skill that isn't among the matched or missing skills (an invented
requirement), it's discarded and the template text is used. A test covers this.

## Real-data check (2026-12-05)

These are observations from a manual run, not eval metrics. It used a sample "backend
engineer, Python/Go, remote, Germany" profile, inside a transaction that was rolled back:

- Cold start: the top 5 were all backend or software-engineering roles (remote or in Berlin).
- About 200 candidates were scored, in about 40 ms once the embedding model was warm.

## Known limitations

- **Skill data.** Skill coverage is UNKNOWN for most jobs because LLM extraction has only covered 74 of 1,206 jobs (Groq's daily token limit on our account; the queue drains a little each day). Until then, semantic similarity carries more of the ranking. Example: a "Senior UX/UI Designer" posting still reached #6 for the backend profile above, and its extracted required skills would push it down.
- **Locations.** Same gazetteer limits as search: small cities only match by name, and there's no currency conversion.
- **Short-name skills.** One- and two-letter skills ("Go", "R", "C") aren't found by the rule-based parser. The LLM parser and user correction cover them.
- **No logging of impressions.** Recommendations shown to the user aren't logged yet. Phase 8's click-through metrics need impression logs.

## Tests

- `tests/test_profile.py`:
  - PDF and DOCX extraction (built in memory)
  - nine kinds of bad file
  - schema strictness and the no-contact-fields rule
  - LLM output cleaning, the rules fallback, quoting of the resume text
  - saving and re-saving
  - seniority words left out of the embedded text
- `tests/test_ranking_units.py`:
  - each feature's edge cases, weights summing to 1
  - personalisation: no change below the minimum, the right feature gains weight, bounded changes, affinity
  - the company cap
  - explanation reasons and concerns
  - the LLM summary accepted when grounded, rejected when it invents a skill
- `tests/test_recommendations.py` (real Postgres, pinned vectors):
  - cold start, skill-generator finds, the score equalling the sum of contributions
  - freshness and location ordering, the company cap
  - acted-on jobs excluded, personalisation vs `personalised=false`
  - the whole API flow: create user → upload → review → save → recommend → interact → summary
  - API errors

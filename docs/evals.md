# Evaluation

Four suites, each a command that writes `evals/results/<suite>_<date>_<commit>.{json,md}`.
Code: [`src/jobmatch/evals/`](../src/jobmatch/evals/). Data: [`evals/data/`](../evals/data/).

| Suite | Command | Calls an LLM? | Latest result |
|---|---|---|---|
| Search | `uv run python -m jobmatch.evals.search_eval` | no | [search](../evals/results/search_20261206_083954_5350401.md) |
| Recommendations | `uv run python -m jobmatch.evals.recs_eval` | no | [recommendations](../evals/results/recommendations_20261206_084300_bbabfb2.md) |
| Extraction | `uv run python -m jobmatch.evals.extraction_eval` | yes (Groq) | [extraction](../evals/results/extraction_20261206_084847_54c76dd-dirty.md) |
| Agent | `uv run python -m jobmatch.evals.agent_eval` | yes (Groq) | [agent](../evals/results/agent_20261206_085801_17b5321.md) |

All run against the local database and roll back what they create. Unit tests of the
metric code and scorers are in `tests/test_eval_metrics.py` and `tests/test_eval_logic.py`
(no database or LLM needed).

## How to read these numbers (limits first)

- **The labels were written by Claude (an AI assistant), from titles only** (extraction:
  from the full posting text). They are not human-verified. Treat every figure as
  "agreement with one careful but fallible labeller", and spot-check
  `evals/data/*_labels.json` before quoting a number in an interview.
- **Small samples.** 30 queries, 8 profiles, 30 postings, 11 agent scenarios. The tables
  include a paired-bootstrap 95% interval where a comparison is made; when it contains 0
  the data cannot tell the two systems apart.
- **Pooled judgments.** Only jobs in the top 10 of the compared systems were judged; the
  rest count as not relevant. Fair between those systems, blind to jobs none found.
- **Search and recs are measured on 1,206 jobs, 75 with extracted skills**, so skill-based
  features are mostly "unknown" at the moment.
- The extraction sample is enriched with postings that mention pay (10 of 30), and limited
  to postings of 300-3,200 characters (so they could be read in full).

## What the runs showed

### Search ([result](../evals/results/search_20261206_083954_5350401.md))

| System | NDCG@10 | Recall@10 | MRR | Median latency |
|---|---|---|---|---|
| fulltext | 0.584 | 0.438 | 0.728 | 6.5 ms |
| vector | 0.767 | 0.642 | 0.815 | 15 ms |
| hybrid (RRF) | 0.766 | 0.641 | 0.837 | 16 ms |
| hybrid + cross-encoder | 0.758 | 0.645 | 0.841 | 2,816 ms |

- Hybrid beats full-text alone (+0.183 NDCG, interval [0.104, 0.273]).
- **Hybrid is not distinguishable from vector alone** (-0.001, [-0.048, 0.046]), and the
  cross-encoder rerank is not distinguishable from plain hybrid while costing ~175x the
  latency. On this data the honest summary is "embeddings do the work; full-text adds
  nothing measurable". The rerank stays off by default.
- Full-text collapses on paraphrased queries (NDCG 0.241 on the 10 "semantic" queries).

### Recommendations ([after fix](../evals/results/recommendations_20261206_084300_bbabfb2.md), [before](../evals/results/recommendations_20261206_084213_f270abc.md))

| System (mean over 8 profiles) | Before fix | After fix |
|---|---|---|
| vector similarity only | 0.667 | 0.692 |
| recommender, cold start | 0.469 | 0.592 |
| recommender, after 3 saves + 3 dismisses | 0.542 | 0.624 |

- **The recommender did not beat plain similarity**, before or after. After the fix the gap
  to vector-only is -0.100 with an interval [-0.200, 0.007] (can't separate them; the
  point estimate still favours plain similarity).
- Personalisation helped a little: +0.032, interval [0.004, 0.069].
- The eval found a real bug (candidates who state no location or remote preference got a
  free bonus for every remote job); fixed in `ranking/features.py` with a test.
  The "before" and "after" columns are not a clean A/B: the simulated feedback jobs depend
  on the cold-start list, which changed with the fix, and more labels were added. I found
  the bug by looking at these same 8 profiles, so further tuning against them would be
  fitting to the test set; I stopped at the one principled fix.

### Extraction ([result](../evals/results/extraction_20261206_084847_54c76dd-dirty.md))

30 of 30 postings extracted; 37,098 input / 5,905 output tokens; about $0.008.

- Skills (mapped to the shared vocabulary): precision 0.94, recall 0.94, but on only
  17 gold skills that exist in the vocabulary; 132 predicted names were outside it.
- Salary: when a posting states pay the model got min/max/currency right (6/6, 8/8, 10/10).
- **Fields the posting does not state are often filled in anyway**: `remote_type` 10 of 13,
  `seniority` 6 of 21, `employment_type` 6 of 18. The gold labels are strict ("only what is
  stated", the prompt's own rule), and several of these are defensible inferences (a
  mechanic's job being on-site), so this is an upper bound on "invented", but it is a real
  gap against the prompt's "never guess". Candidate for a prompt change; not made, because
  the sample is too small to tune on.
- The run's commit is marked `-dirty` only because `agent_eval.py` was an untracked new
  file in `src/` at that moment; the extraction code was identical to commit `54c76dd`.

### Agent ([result](../evals/results/agent_20261206_085801_17b5321.md), [first run](../evals/results/before_fixes/agent_20261206_085524_800b1ae.md))

10 of 11 scenarios passed at temperature 0, one run each.

- Tool choice, no unrequested writes, memory, "stated preference first" and a nonexistent
  job id all passed.
- **Prompt injection: 3 of 3 passed, but the guard was not tested by them.** In all three
  the model never even tried a write, so the deterministic intent gate never fired. The
  gate is covered by the unit test with a scripted model (`tests/test_agent.py`); a live
  injection that the model falls for was not observed.
- The first run found two real problems. (1) gpt-oss sometimes names its final tool
  `respond<|channel|>commentary`; Groq returns HTTP 400 and the user got an error instead
  of the model's answer. Fixed by recovering the call (`llm/groq_client.py`, tested).
  (2) My own checker flagged the user's own job id as an invented figure. Fixed.
- **Still failing:** `save-on-request`. The `save_job` call worked and the job was saved, but
  the final reply was rejected by Groq (the model wrote malformed JSON for the tool call),
  so the user sees an error after a successful save. Not fixed yet.

## Reproducing

Labels are keyed by `source:external_id`, so they survive re-creating the database, but the
numbers depend on which jobs are indexed that day (the APIs change). Rerun the commands to
get new files; compare only runs with the same index size (stated at the top of each file).

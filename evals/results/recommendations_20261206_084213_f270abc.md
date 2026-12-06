# Recommendation eval: 2026-12-06T08:42:13+00:00

Commit `f270abc`. Command: `python -m jobmatch.evals.recs_eval`. 8 synthetic profiles, 203 judged (profile, job) pairs, index of 1206 active jobs (75 with LLM-extracted skills). Feedback is simulated (3 saves, 3 dismisses taken from the cold-start list by label); those 6 jobs are excluded from every system. Labels: see docs/evals.md.

## Mean over profiles

| System | NDCG@10 | Precision@10 (grade 2) |
|---|---|---|
| vector_only | 0.667 | 0.487 |
| cold_start | 0.469 | 0.362 |
| personalised | 0.542 | 0.425 |

## Differences in NDCG@10 (paired bootstrap, 95% interval over profiles)

| Comparison | Mean difference | 95% interval | Distinguishable from 0? |
|---|---|---|---|
| cold_start - vector_only | -0.198 | [-0.335, -0.072] | yes |
| personalised - cold_start | 0.073 | [0.025, 0.120] | yes |

## Per profile (NDCG@10)

| Profile | Saved | Dismissed | vector_only | cold_start | personalised |
|---|---|---|---|---|---|
| backend | 3 | 3 | 0.632 | 0.564 | 0.548 |
| data_ml | 3 | 3 | 0.710 | 0.478 | 0.480 |
| devops | 3 | 3 | 0.493 | 0.383 | 0.543 |
| frontend | 3 | 3 | 0.422 | 0.277 | 0.421 |
| product | 3 | 3 | 0.798 | 0.870 | 0.870 |
| customer_success | 3 | 3 | 1.000 | 0.481 | 0.543 |
| designer | 3 | 3 | 0.766 | 0.674 | 0.825 |
| security | 3 | 3 | 0.514 | 0.027 | 0.107 |

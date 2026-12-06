# Recommendation eval: 2026-12-06T08:43:00+00:00

Commit `bbabfb2`. Command: `python -m jobmatch.evals.recs_eval`. 8 synthetic profiles, 240 judged (profile, job) pairs, index of 1206 active jobs (75 with LLM-extracted skills). Feedback is simulated (3 saves, 3 dismisses taken from the cold-start list by label); those 6 jobs are excluded from every system. Labels: see docs/evals.md.

## Mean over profiles

| System | NDCG@10 | Precision@10 (grade 2) |
|---|---|---|
| vector_only | 0.692 | 0.512 |
| cold_start | 0.592 | 0.463 |
| personalised | 0.624 | 0.500 |

## Differences in NDCG@10 (paired bootstrap, 95% interval over profiles)

| Comparison | Mean difference | 95% interval | Distinguishable from 0? |
|---|---|---|---|
| cold_start - vector_only | -0.100 | [-0.200, 0.007] | no |
| personalised - cold_start | 0.032 | [0.004, 0.069] | yes |

## Per profile (NDCG@10)

| Profile | Saved | Dismissed | vector_only | cold_start | personalised |
|---|---|---|---|---|---|
| backend | 3 | 3 | 0.632 | 0.679 | 0.743 |
| data_ml | 3 | 3 | 0.666 | 0.566 | 0.571 |
| devops | 3 | 3 | 0.472 | 0.578 | 0.586 |
| frontend | 3 | 3 | 0.460 | 0.160 | 0.160 |
| product | 3 | 3 | 0.863 | 0.686 | 0.686 |
| customer_success | 3 | 3 | 1.000 | 0.708 | 0.860 |
| designer | 3 | 3 | 0.831 | 0.905 | 0.905 |
| security | 3 | 3 | 0.610 | 0.451 | 0.477 |

"""Ranking metrics, written out by hand so each line can be explained.

All functions take:
  ranked    the ids a system returned, best first
  grades    id -> relevance grade (0 = not relevant, 1 = related, 2 = clearly right).
            An id missing from `grades` counts as 0 (see "pooling" in docs/evals.md).

Definitions (k = cut-off, usually 10):
  recall@k   share of ALL relevant jobs that appear in the top k
  MRR        1 / rank of the first relevant result (0 if none), averaged over queries
  NDCG@k     rewards putting highly graded jobs early; 1.0 = the best possible order.
             DCG = sum(gain_i / log2(i + 1)) with gain = 2^grade - 1,
             NDCG = DCG / DCG of the ideal order.
Reference: Järvelin & Kekäläinen (2002), the standard NDCG definition.
"""

import math
from collections.abc import Mapping, Sequence


def relevant_ids(grades: Mapping[int, int], min_grade: int = 1) -> set[int]:
    return {item for item, grade in grades.items() if grade >= min_grade}


def recall_at_k(
    ranked: Sequence[int], grades: Mapping[int, int], k: int, min_grade: int = 1
) -> float | None:
    """None when the query has no relevant job at all (it can't be scored)."""
    relevant = relevant_ids(grades, min_grade)
    if not relevant:
        return None
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(
    ranked: Sequence[int], grades: Mapping[int, int], min_grade: int = 1
) -> float | None:
    relevant = relevant_ids(grades, min_grade)
    if not relevant:
        return None
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1 / position
    return 0.0


def _dcg(gains: Sequence[int]) -> float:
    return sum(
        ((1 << grade) - 1) / math.log2(position + 1) for position, grade in enumerate(gains, 1)
    )


def ndcg_at_k(ranked: Sequence[int], grades: Mapping[int, int], k: int) -> float | None:
    ideal = sorted(grades.values(), reverse=True)[:k]
    best = _dcg(ideal)
    if best == 0:
        return None
    return _dcg([grades.get(item, 0) for item in ranked[:k]]) / best


def precision_at_k(
    ranked: Sequence[int], grades: Mapping[int, int], k: int, min_grade: int = 1
) -> float:
    """Share of the top k that is relevant. Dividing by k (not len) punishes short lists."""
    relevant = relevant_ids(grades, min_grade)
    return len([item for item in ranked[:k] if item in relevant]) / k


def mean(values: Sequence[float | None]) -> float | None:
    """Average of the scorable queries (None entries are skipped)."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], rounds: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean difference (a - b) over queries, with a 95% bootstrap interval.

    With only ~30 queries, a gap of 0.01 between two systems is noise. This
    resamples the queries (with replacement) `rounds` times and recomputes
    the mean difference each time; the 2.5th and 97.5th percentiles bound it.
    If the interval contains 0, the data cannot tell the systems apart.
    The seed is fixed so the same inputs give the same interval.
    """
    import random

    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(rounds))
    return sum(diffs) / n, means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]

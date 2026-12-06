"""The metrics are checked against small cases worked out by hand."""

import math

from jobmatch.evals.metrics import (
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

GRADES = {1: 2, 2: 1, 3: 0, 4: 2}  # relevant: 1, 2, 4


def test_recall_counts_relevant_found_in_top_k() -> None:
    assert recall_at_k([1, 3, 2], GRADES, k=2) == 1 / 3  # only job 1 of {1, 2, 4}
    assert recall_at_k([1, 3, 2], GRADES, k=3) == 2 / 3
    assert recall_at_k([9, 8], GRADES, k=2) == 0.0


def test_recall_min_grade_two_counts_only_clear_matches() -> None:
    assert recall_at_k([2, 1], GRADES, k=1, min_grade=2) == 0.0  # job 2 is only grade 1
    assert recall_at_k([1, 4], GRADES, k=2, min_grade=2) == 1.0


def test_query_without_relevant_jobs_is_not_scored() -> None:
    assert recall_at_k([1], {1: 0}, k=5) is None
    assert reciprocal_rank([1], {1: 0}) is None
    assert ndcg_at_k([1], {1: 0}, k=5) is None


def test_reciprocal_rank() -> None:
    assert reciprocal_rank([3, 9, 2], GRADES) == 1 / 3
    assert reciprocal_rank([1], GRADES) == 1.0
    assert reciprocal_rank([9], GRADES) == 0.0


def test_ndcg_is_one_for_the_ideal_order_and_lower_otherwise() -> None:
    assert ndcg_at_k([1, 4, 2, 3], GRADES, k=4) == 1.0
    worse = ndcg_at_k([3, 2, 4, 1], GRADES, k=4)
    assert worse is not None and 0 < worse < 1


def test_ndcg_matches_a_hand_computed_value() -> None:
    # Ranked [2, 1]: gains 2^1-1=1 and 2^2-1=3.  DCG = 1/log2(2) + 3/log2(3).
    # Ideal [2, 1, 1...] for k=2 is grades 2,2: 3/1 + 3/log2(3).
    dcg = 1 / 1 + 3 / math.log2(3)
    ideal = 3 / 1 + 3 / math.log2(3)
    assert math.isclose(ndcg_at_k([2, 1], GRADES, k=2) or 0, dcg / ideal)


def test_precision_divides_by_k_even_for_short_lists() -> None:
    assert precision_at_k([1], GRADES, k=4) == 0.25


def test_mean_skips_unscorable_queries() -> None:
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None


def test_bootstrap_interval_excludes_zero_for_a_consistent_gain() -> None:
    from jobmatch.evals.metrics import paired_bootstrap

    better = [0.9, 0.8, 0.85, 0.9, 0.95, 0.8]
    worse = [0.5, 0.4, 0.45, 0.5, 0.55, 0.4]
    diff, low, high = paired_bootstrap(better, worse, rounds=2000)
    assert math.isclose(diff, 0.4) and low > 0 and high >= diff


def test_bootstrap_interval_contains_zero_for_noise() -> None:
    from jobmatch.evals.metrics import paired_bootstrap

    a = [0.9, 0.5, 0.7, 0.6, 0.8, 0.4]
    b = [0.5, 0.9, 0.6, 0.7, 0.4, 0.8]  # same values shuffled: no real difference
    _, low, high = paired_bootstrap(a, b, rounds=2000)
    assert low < 0 < high

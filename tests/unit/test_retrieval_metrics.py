from math import log2

import pytest

from ragbench.evaluators.retrieval.metrics import (
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_counts_missed_documents_against_total():
    assert recall_at_k([0, 1, 2], relevant_count=3, k=2) == pytest.approx(1 / 3)
    assert recall_at_k([], relevant_count=3, k=2) == 0.0


def test_precision_uses_cutoff_for_short_rankings():
    assert precision_at_k([2, 0], k=4) == 0.25
    assert precision_at_k([], k=4) == 0.0


def test_hit_rate_checks_only_the_prefix():
    assert hit_rate_at_k([0, 2], k=1) == 0.0
    assert hit_rate_at_k([0, 2], k=2) == 1.0
    assert hit_rate_at_k([], k=2) == 0.0


def test_mrr_uses_first_hit_within_cutoff():
    assert mrr_at_k([0, 0, 1, 3], k=4) == pytest.approx(1 / 3)
    assert mrr_at_k([0, 0, 1, 3], k=2) == 0.0
    assert mrr_at_k([], k=2) == 0.0


def test_ndcg_discounts_graded_relevance_by_rank():
    expected = (1 + 3 / log2(3)) / (3 + 1 / log2(3))
    assert ndcg_at_k([1, 2], [1, 2], k=2) == pytest.approx(expected)
    assert ndcg_at_k([2, 1], [1, 2], k=2) == 1.0
    assert ndcg_at_k([1, 2], [1, 2], k=1) == pytest.approx(1 / 3)


def test_ndcg_handles_unjudged_short_and_empty_rankings():
    assert ndcg_at_k([0, 1], [1, 2], k=3) == pytest.approx(
        (1 / log2(3)) / (3 + 1 / log2(3))
    )
    assert ndcg_at_k([], [1, 2], k=3) == 0.0


def test_ndcg_keeps_large_relevance_grades_finite():
    grade = 10**30
    assert ndcg_at_k([grade - 1, grade], [grade - 1, grade], k=1) == 0.5

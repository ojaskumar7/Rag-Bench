"""Retrieval metrics on relevance grades in returned ranking order.

Use grade zero for unjudged results, positive integers for relevant results,
and a positive cutoff. Recall and nDCG require nonempty ground truth.
"""

from collections.abc import Sequence
from math import fsum, ldexp, log2


def recall_at_k(grades: Sequence[int], relevant_count: int, k: int) -> float:
    return sum(grade > 0 for grade in grades[:k]) / relevant_count


def precision_at_k(grades: Sequence[int], k: int) -> float:
    return sum(grade > 0 for grade in grades[:k]) / k


def hit_rate_at_k(grades: Sequence[int], k: int) -> float:
    return float(any(grade > 0 for grade in grades[:k]))


def mrr_at_k(grades: Sequence[int], k: int) -> float:
    for rank, grade in enumerate(grades[:k], start=1):
        if grade > 0:
            return 1 / rank
    return 0.0


def ndcg_at_k(grades: Sequence[int], relevant_grades: Sequence[int], k: int) -> float:
    ideal_grades = sorted(relevant_grades, reverse=True)[:k]
    max_grade = ideal_grades[0]
    return _scaled_dcg(grades[:k], max_grade) / _scaled_dcg(ideal_grades, max_grade)


def _scaled_dcg(grades: Sequence[int], max_grade: int) -> float:
    # The same scaling cancels in the ratio and keeps large grades finite.
    baseline = ldexp(1.0, -max_grade)
    return fsum(
        (ldexp(1.0, grade - max_grade) - baseline) / log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )

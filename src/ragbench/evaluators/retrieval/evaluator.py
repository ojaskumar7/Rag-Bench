"""Score a dataset's validated rankings without calling its retriever."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean

from ragbench.core.models import Dataset, QuerySample, RetrievedDocument
from ragbench.evaluators.retrieval.metrics import (
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

ScoresByK = dict[int, dict[str, float]]


@dataclass
class RetrievalEvaluation:
    """Per-query scores and their macro averages, indexed by cutoff."""

    per_query: dict[str, ScoresByK]
    aggregate: ScoresByK


def evaluate_retrieval(
    dataset: Dataset,
    rankings: Mapping[str, Sequence[RetrievedDocument]],
    k_values: Sequence[int],
) -> RetrievalEvaluation:
    """Score validated rankings with one entry for each dataset query."""
    cutoffs = tuple(k_values)
    if not cutoffs or any(type(k) is not int or k < 1 for k in cutoffs):
        raise ValueError("k_values must contain positive integers")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("k_values must be unique")

    query_ids = {sample.query_id for sample in dataset.queries}
    if query_ids != rankings.keys():
        missing = sorted(query_ids - rankings.keys())
        unexpected = sorted(rankings.keys() - query_ids)
        raise ValueError(
            f"rankings must match dataset query IDs (missing: {missing}, unexpected: {unexpected})"
        )

    per_query = {
        sample.query_id: _score_query(sample, rankings[sample.query_id], cutoffs)
        for sample in dataset.queries
    }
    first_query = dataset.queries[0].query_id
    aggregate = {
        k: {
            metric: mean(scores[k][metric] for scores in per_query.values())
            for metric in per_query[first_query][k]
        }
        for k in cutoffs
    }
    return RetrievalEvaluation(per_query=per_query, aggregate=aggregate)


def _score_query(
    sample: QuerySample, ranking: Sequence[RetrievedDocument], cutoffs: Sequence[int]
) -> ScoresByK:
    relevance = {item.doc_id: item.relevance for item in sample.relevant_documents}
    relevant_grades = list(relevance.values())
    grades = [relevance.get(item.doc_id, 0) for item in ranking[: max(cutoffs)]]
    return {
        k: {
            "recall": recall_at_k(grades, len(relevance), k),
            "precision": precision_at_k(grades, k),
            "hit_rate": hit_rate_at_k(grades, k),
            "mrr": mrr_at_k(grades, k),
            "ndcg": ndcg_at_k(grades, relevant_grades, k),
        }
        for k in cutoffs
    }

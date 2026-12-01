"""Score a dataset's validated rankings without calling its retriever."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean

from ragbench.core.config import BUILTIN_METRICS
from ragbench.core.exceptions import MetricError
from ragbench.core.models import Dataset, QuerySample, RetrievedDocument
from ragbench.evaluators.retrieval.metrics import (
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

ScoresByK = dict[int, dict[str, float]]
RetrievalMetric = Callable[[QuerySample, Sequence[RetrievedDocument], int], float]


@dataclass
class RetrievalEvaluation:
    """Per-query scores and their macro averages, indexed by cutoff."""

    per_query: dict[str, ScoresByK]
    aggregate: ScoresByK


def evaluate_retrieval(
    dataset: Dataset,
    rankings: Mapping[str, Sequence[RetrievedDocument]],
    k_values: Sequence[int],
    *,
    metrics: Sequence[str] | None = None,
    custom_metrics: Mapping[str, RetrievalMetric] | None = None,
) -> RetrievalEvaluation:
    """Score validated rankings. Register custom metrics by passing a name-to-callable map."""
    cutoffs = tuple(k_values)
    if not cutoffs or any(type(k) is not int or k < 1 for k in cutoffs):
        raise ValueError("k_values must contain positive integers")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("k_values must be unique")

    custom = custom_metrics or {}
    names = tuple((*BUILTIN_METRICS, *custom) if metrics is None else metrics)
    if set(BUILTIN_METRICS).intersection(custom):
        raise ValueError("custom metrics cannot replace built-in metrics")
    if (
        not names
        or len(set(names)) != len(names)
        or set(names).difference(BUILTIN_METRICS, custom)
    ):
        raise ValueError("metrics must contain unique, registered names")

    query_ids = {sample.query_id for sample in dataset.queries}
    if query_ids != rankings.keys():
        missing = sorted(query_ids - rankings.keys())
        unexpected = sorted(rankings.keys() - query_ids)
        raise ValueError(
            f"rankings must match dataset query IDs (missing: {missing}, unexpected: {unexpected})"
        )

    per_query = {
        sample.query_id: _score_query(
            sample, rankings[sample.query_id], cutoffs, names, custom
        )
        for sample in dataset.queries
    }
    return RetrievalEvaluation(per_query=per_query, aggregate=macro_average(per_query))


def macro_average(per_query: Mapping[str, ScoresByK]) -> ScoresByK:
    if not per_query:
        return {}
    return {
        k: {
            metric: mean(scores[k][metric] for scores in per_query.values())
            for metric in metrics
        }
        for k, metrics in next(iter(per_query.values())).items()
    }


def _score_query(
    sample: QuerySample,
    ranking: Sequence[RetrievedDocument],
    cutoffs: Sequence[int],
    names: Sequence[str],
    custom: Mapping[str, RetrievalMetric],
) -> ScoresByK:
    relevance = {item.doc_id: item.relevance for item in sample.relevant_documents}
    relevant_grades = list(relevance.values())
    grades = [relevance.get(item.doc_id, 0) for item in ranking[: max(cutoffs)]]
    scores: ScoresByK = {}
    for k in cutoffs:
        builtin = {
            "recall": recall_at_k(grades, len(relevance), k),
            "precision": precision_at_k(grades, k),
            "hit_rate": hit_rate_at_k(grades, k),
            "mrr": mrr_at_k(grades, k),
            "ndcg": ndcg_at_k(grades, relevant_grades, k),
        }
        prefix = tuple(ranking[:k])
        scores[k] = {
            name: builtin[name]
            if name in builtin
            else _custom_score(name, custom[name], sample, prefix, k)
            for name in names
        }
    return scores


def _custom_score(
    name: str,
    metric: RetrievalMetric,
    sample: QuerySample,
    prefix: Sequence[RetrievedDocument],
    k: int,
) -> float:
    try:
        value = metric(sample, prefix, k)
        if (
            type(value) not in (int, float)
            or not isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("expected a finite number from 0 to 1")
        return float(value)
    except Exception as error:
        raise MetricError(
            f"metric {name!r} failed for query {sample.query_id!r} at k={k}: {error}"
        ) from error

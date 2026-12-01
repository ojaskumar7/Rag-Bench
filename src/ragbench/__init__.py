"""Stable public API for retrieval evaluation and adapter development."""

from ragbench.core.exceptions import (
    ConfigError,
    DatasetError,
    MetricError,
    RAGBenchError,
    ReportError,
    RetrievalError,
)
from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import (
    Dataset,
    QuerySample,
    RelevantDocument,
    RetrievedDocument,
)
from ragbench.datasets import load_dataset
from ragbench.evaluation.experiment import run_experiment
from ragbench.evaluation.result import RunResult
from ragbench.evaluation.runner import run_retrieval
from ragbench.evaluators.retrieval.evaluator import (
    RetrievalEvaluation,
    RetrievalMetric,
    evaluate_retrieval,
)

__all__ = [
    "BaseRetriever",
    "ConfigError",
    "Dataset",
    "DatasetError",
    "MetricError",
    "QuerySample",
    "RAGBenchError",
    "RelevantDocument",
    "ReportError",
    "RetrievalError",
    "RetrievalEvaluation",
    "RetrievalMetric",
    "RetrievedDocument",
    "RunResult",
    "evaluate_retrieval",
    "load_dataset",
    "run_experiment",
    "run_retrieval",
]

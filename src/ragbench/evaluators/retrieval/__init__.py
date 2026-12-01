"""Adapter-independent retrieval scoring."""

from ragbench.evaluators.retrieval.evaluator import (
    RetrievalEvaluation,
    evaluate_retrieval,
)

__all__ = ["RetrievalEvaluation", "evaluate_retrieval"]

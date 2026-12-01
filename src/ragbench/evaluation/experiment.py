"""Run a configured retrieval experiment."""

from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from ragbench.core.config import RetrieverConfig, load_run_config
from ragbench.core.exceptions import ConfigError
from ragbench.core.interfaces import BaseRetriever
from ragbench.datasets.loader import load_dataset_with_hash
from ragbench.evaluation.result import RunMetadata, RunResult
from ragbench.evaluation.runner import run_retrieval
from ragbench.evaluators.retrieval import evaluate_retrieval
from ragbench.evaluators.retrieval.evaluator import ScoresByK


def run_experiment(config_path: str | Path) -> RunResult:
    """Load a trusted config, run its adapter, and build a retrieval result."""
    started_at = datetime.now(UTC)
    config_path = Path(config_path).absolute()
    config = load_run_config(config_path)
    dataset_path = config_path.parent / config.dataset.path
    dataset, dataset_sha256 = load_dataset_with_hash(dataset_path)
    retriever = _load_adapter(config.retriever)
    evaluation = config.evaluation
    rankings = run_retrieval(dataset, retriever, max(evaluation.k_values))
    scores = evaluate_retrieval(dataset, rankings, evaluation.k_values)

    def configured_metrics(scores_by_k: ScoresByK) -> ScoresByK:
        return {
            k: {metric: values[metric] for metric in evaluation.metrics}
            for k, values in scores_by_k.items()
        }

    return RunResult(
        metadata=RunMetadata(
            run_id=uuid4(),
            config=config,
            config_path=config_path,
            dataset_path=dataset_path,
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.version,
            dataset_sha256=dataset_sha256,
            ragbench_version=version("ragbench"),
            started_at=started_at,
            completed_at=datetime.now(UTC),
        ),
        per_query={
            query_id: configured_metrics(values)
            for query_id, values in scores.per_query.items()
        },
        aggregate=configured_metrics(scores.aggregate),
    )


def _load_adapter(config: RetrieverConfig) -> BaseRetriever:
    identity = f"{config.module}.{config.class_name}"
    try:
        adapter_class = getattr(import_module(config.module), config.class_name)
        if not isinstance(adapter_class, type) or not issubclass(
            adapter_class, BaseRetriever
        ):
            raise TypeError("adapter class must inherit BaseRetriever")
        return adapter_class()
    except Exception as error:
        raise ConfigError(
            f"could not initialize adapter {identity!r}: {type(error).__name__}: {error}"
        ) from error

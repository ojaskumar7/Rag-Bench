"""Run a configured performance benchmark and record the workload identity."""

from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from ragbench.core.interfaces import BaseRetriever
from ragbench.datasets.loader import load_dataset_with_hash, load_typed_dataset
from ragbench.evaluation.components import load_component
from ragbench.evaluation.result import ExperimentMetadata
from ragbench.generation.interfaces import BaseGenerator
from ragbench.generation.models import GenerationDataset
from ragbench.performance import benchmark
from ragbench.performance.config import PerformanceRunConfig
from ragbench.performance.models import PerformanceEvaluation


class PerformanceRunMetadata(ExperimentMetadata):
    config: PerformanceRunConfig
    aggregation: str = "benchmark"


class PerformanceRunResult(PerformanceEvaluation):
    metadata: PerformanceRunMetadata


def run_performance_experiment(
    config_path: Path, config: PerformanceRunConfig
) -> PerformanceRunResult:
    started = datetime.now(UTC)
    dataset_path = config_path.parent / config.dataset.path
    settings = config.evaluation
    if settings.mode == "retrieval":
        dataset, dataset_sha256 = load_dataset_with_hash(dataset_path)
    else:
        dataset, dataset_sha256 = load_typed_dataset(dataset_path, GenerationDataset)

    retriever = generator = None
    if config.retriever is not None:
        adapter = config.retriever
        retriever = load_component(
            adapter.module, adapter.class_name, BaseRetriever, "retriever"
        )
    if config.generator is not None:
        adapter = config.generator
        generator = load_component(
            adapter.module, adapter.class_name, BaseGenerator, "generator"
        )

    result = benchmark(dataset, settings, retriever=retriever, generator=generator)
    return PerformanceRunResult(
        settings=result.settings,
        environment=result.environment,
        warmup=result.warmup,
        observations=result.observations,
        summary=result.summary,
        metadata=PerformanceRunMetadata(
            config=config,
            config_path=config_path,
            run_id=uuid4(),
            dataset_path=dataset_path,
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.version,
            dataset_sha256=dataset_sha256,
            ragbench_version=version("ragbench"),
            started_at=started,
            completed_at=datetime.now(UTC),
        ),
    )

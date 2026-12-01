"""Run a configured generation experiment and record its inputs."""

from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from ragbench.datasets.loader import load_typed_dataset
from ragbench.evaluation.components import load_component
from ragbench.evaluation.result import ExperimentMetadata
from ragbench.generation.config import GenerationRunConfig
from ragbench.generation.evaluator import GenerationEvaluation, evaluate_generation
from ragbench.generation.interfaces import BaseGenerationJudge, BaseGenerator
from ragbench.generation.models import GenerationDataset


class GenerationRunMetadata(ExperimentMetadata):
    config: GenerationRunConfig


class GenerationRunResult(GenerationEvaluation):
    metadata: GenerationRunMetadata


def run_generation_experiment(
    config_path: Path, config: GenerationRunConfig
) -> GenerationRunResult:
    started_at = datetime.now(UTC)
    dataset_path = config_path.parent / config.dataset.path
    dataset, dataset_sha256 = load_typed_dataset(dataset_path, GenerationDataset)
    adapter = config.generator
    generator = load_component(
        adapter.module, adapter.class_name, BaseGenerator, "generator"
    )
    judge_config = config.evaluation.judge
    judge = None
    if judge_config is not None:
        judge = load_component(
            judge_config.module, judge_config.class_name, BaseGenerationJudge, "judge"
        )

    scores = evaluate_generation(
        dataset,
        generator,
        judge=judge,
        judge_settings=judge_config.settings if judge_config is not None else None,
    )
    return GenerationRunResult(
        per_query=scores.per_query,
        aggregate=scores.aggregate,
        judge_settings=scores.judge_settings,
        metadata=GenerationRunMetadata(
            config=config,
            config_path=config_path,
            run_id=uuid4(),
            dataset_path=dataset_path,
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.version,
            dataset_sha256=dataset_sha256,
            ragbench_version=version("ragbench"),
            started_at=started_at,
            completed_at=datetime.now(UTC),
        ),
    )

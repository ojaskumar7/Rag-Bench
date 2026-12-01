"""Run a configured robustness suite using the shared artifact conventions."""

from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import model_validator

from ragbench.core.config import (
    DatasetConfig,
    ExperimentConfig,
    OutputConfig,
    _ConfigModel,
)
from ragbench.datasets.loader import load_typed_dataset
from ragbench.evaluation.components import load_component
from ragbench.evaluation.result import ExperimentMetadata
from ragbench.generation.config import GeneratorConfig
from ragbench.robustness.evaluator import (
    BaseRobustnessAdapter,
    RobustnessEvaluation,
    evaluate_robustness,
)
from ragbench.robustness.models import RobustnessSuite


class RobustnessConfig(_ConfigModel):
    type: Literal["robustness"]


class RobustnessRunConfig(_ConfigModel):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    adapter: GeneratorConfig
    evaluation: RobustnessConfig
    output: OutputConfig

    @model_validator(mode="after")
    def check_output_formats(self) -> Self:
        if len(self.output.formats) != len(set(self.output.formats)):
            raise ValueError("output.formats must be unique")
        return self


class RobustnessRunMetadata(ExperimentMetadata):
    config: RobustnessRunConfig
    aggregation: str = "case_counts"


class RobustnessRunResult(RobustnessEvaluation):
    metadata: RobustnessRunMetadata


def run_robustness_experiment(
    config_path: Path, config: RobustnessRunConfig
) -> RobustnessRunResult:
    started = datetime.now(UTC)
    dataset_path = config_path.parent / config.dataset.path
    suite, dataset_sha256 = load_typed_dataset(dataset_path, RobustnessSuite)
    adapter = load_component(
        config.adapter.module,
        config.adapter.class_name,
        BaseRobustnessAdapter,
        "robustness adapter",
    )
    result = evaluate_robustness(suite, adapter)
    return RobustnessRunResult(
        per_query=result.per_query,
        summary=result.summary,
        metadata=RobustnessRunMetadata(
            config=config,
            config_path=config_path,
            run_id=uuid4(),
            dataset_path=dataset_path,
            dataset_name=suite.dataset_name,
            dataset_version=suite.version,
            dataset_sha256=dataset_sha256,
            ragbench_version=version("ragbench"),
            started_at=started,
            completed_at=datetime.now(UTC),
        ),
    )

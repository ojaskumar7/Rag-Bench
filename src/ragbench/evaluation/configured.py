"""Dispatch configured experiments by evaluator type."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

from ragbench.core.config import read_config, validate_config, validate_retrieval_config
from ragbench.core.exceptions import ConfigError
from ragbench.evaluation.experiment import run_retrieval_experiment
from ragbench.evaluation.result import RunResult
from ragbench.generation.config import GenerationRunConfig
from ragbench.generation.experiment import (
    GenerationRunResult,
    run_generation_experiment,
)
from ragbench.performance.config import PerformanceRunConfig
from ragbench.performance.experiment import (
    PerformanceRunResult,
    run_performance_experiment,
)
from ragbench.robustness.experiment import (
    RobustnessRunConfig,
    RobustnessRunResult,
    run_robustness_experiment,
)

EvaluatorRun = (
    RunResult | GenerationRunResult | PerformanceRunResult | RobustnessRunResult
)


def run_configured_experiment(config_path: Path) -> EvaluatorRun:
    return prepare_evaluator(config_path)()


def prepare_evaluator(
    config_path: Path, expected_type: str | None = None
) -> Callable[[], EvaluatorRun]:
    config_path = config_path.absolute()
    data = read_config(config_path)
    evaluation = data.get("evaluation") if isinstance(data, dict) else None
    kind = evaluation.get("type") if isinstance(evaluation, dict) else None
    if expected_type is not None and expected_type != kind:
        raise ConfigError(
            f"{str(config_path)!r}: expected evaluation.type {expected_type!r}, found {kind!r}"
        )
    if kind == "generation":
        config = validate_config(config_path, data, GenerationRunConfig)
        if len(config.output.formats) != len(set(config.output.formats)):
            raise ConfigError(
                f"invalid config {str(config_path)!r}: output.formats must be unique"
            )
        return partial(run_generation_experiment, config_path, config)
    if kind == "performance":
        config = validate_config(config_path, data, PerformanceRunConfig)
        return partial(run_performance_experiment, config_path, config)
    if kind == "robustness":
        config = validate_config(config_path, data, RobustnessRunConfig)
        return partial(run_robustness_experiment, config_path, config)
    return partial(
        run_retrieval_experiment,
        config_path,
        validate_retrieval_config(config_path, data),
    )

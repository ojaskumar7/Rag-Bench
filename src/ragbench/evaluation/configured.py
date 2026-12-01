"""Dispatch configured experiments by evaluator type."""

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


def run_configured_experiment(
    config_path: Path,
) -> RunResult | GenerationRunResult | PerformanceRunResult | RobustnessRunResult:
    config_path = config_path.absolute()
    data = read_config(config_path)
    evaluation = data.get("evaluation") if isinstance(data, dict) else None
    if isinstance(evaluation, dict) and evaluation.get("type") == "generation":
        config = validate_config(config_path, data, GenerationRunConfig)
        if len(config.output.formats) != len(set(config.output.formats)):
            raise ConfigError(
                f"invalid config {str(config_path)!r}: output.formats must be unique"
            )
        return run_generation_experiment(config_path, config)
    if isinstance(evaluation, dict) and evaluation.get("type") == "performance":
        config = validate_config(config_path, data, PerformanceRunConfig)
        return run_performance_experiment(config_path, config)
    if isinstance(evaluation, dict) and evaluation.get("type") == "robustness":
        config = validate_config(config_path, data, RobustnessRunConfig)
        return run_robustness_experiment(config_path, config)
    return run_retrieval_experiment(
        config_path, validate_retrieval_config(config_path, data)
    )

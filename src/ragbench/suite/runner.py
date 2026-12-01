"""Run selected evaluators and assess CI thresholds."""

from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from uuid import uuid4

import yaml

from ragbench.core.config import validate_config
from ragbench.core.exceptions import ConfigError, RAGBenchError
from ragbench.evaluation.configured import EvaluatorRun, prepare_evaluator
from ragbench.evaluation.result import RunResult
from ragbench.generation.experiment import GenerationRunResult
from ragbench.performance.experiment import PerformanceRunResult
from ragbench.robustness.experiment import RobustnessRunResult
from ragbench.storage.file_store import load_run
from ragbench.suite.models import (
    EvaluatorResult,
    SuiteConfig,
    SuiteMetadata,
    SuiteRunResult,
    Threshold,
    ThresholdResult,
)


def run_suite(path: str | Path) -> SuiteRunResult:
    started = datetime.now(UTC)
    path = Path(path).absolute()
    try:
        content = path.read_bytes()
        raw = yaml.safe_load(content.decode("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError, ValueError) as error:
        raise ConfigError(
            f"could not load suite config {str(path)!r}: {error}"
        ) from error
    config = validate_config(path, raw, SuiteConfig)
    paths = {
        kind: path.parent / entry.config for kind, entry in config.evaluators.items()
    }
    runs = {
        kind: prepare_evaluator(config_path, kind)
        for kind, config_path in paths.items()
    }

    baseline = None
    if config.baseline_run_id is not None:
        baseline = load_run(
            config.baseline_run_id, path.parent / config.output.directory
        )
        if not isinstance(baseline, SuiteRunResult):
            raise ConfigError("baseline_run_id must refer to a unified suite")

    evaluators = {}
    for kind, execute in runs.items():
        try:
            result = execute()
        except RAGBenchError as error:
            evaluators[kind] = EvaluatorResult(
                passed=False, config_path=paths[kind], error=str(error)
            )
            continue
        baseline_item = baseline.evaluators.get(kind) if baseline else None
        reference = baseline_item.result if baseline_item else None
        thresholds = config.evaluators[kind].thresholds
        scores = result.model_dump(mode="json") if thresholds else {}
        previous = (
            reference.model_dump(mode="json")
            if reference is not None
            and any(item.requires_baseline for item in thresholds.values())
            else {}
        )
        mismatch = _baseline_difference(result, reference) if previous else None
        checks = [
            _check(metric, limit, scores, previous, mismatch)
            for metric, limit in thresholds.items()
        ]
        error = _evaluation_error(result)
        evaluators[kind] = EvaluatorResult(
            passed=error is None and all(item.passed for item in checks),
            config_path=paths[kind],
            result=result,
            checks=checks,
            error=error,
        )

    return SuiteRunResult(
        metadata=SuiteMetadata(
            run_id=uuid4(),
            config=config,
            config_path=path,
            config_sha256=sha256(content).hexdigest(),
            ragbench_version=version("ragbench"),
            started_at=started,
            completed_at=datetime.now(UTC),
        ),
        evaluators=evaluators,
        passed=all(item.passed for item in evaluators.values()),
    )


def _evaluation_error(result: EvaluatorRun) -> str | None:
    if isinstance(result, RunResult) and result.failures and not result.per_query:
        return "No queries scored because retrieval failed."
    if isinstance(result, RobustnessRunResult):
        counts = result.summary.overall
        if counts.failed or counts.errors:
            return f"Robustness checks recorded {counts.failed} failures and {counts.errors} errors."
    return None


def _baseline_difference(
    current: EvaluatorRun, baseline: EvaluatorRun | None
) -> str | None:
    if baseline is None or type(current) is not type(baseline):
        return "matching baseline evaluator unavailable"
    if current.metadata.dataset_sha256 != baseline.metadata.dataset_sha256:
        return "baseline dataset SHA-256 differs"
    if current.metadata.config.evaluation != baseline.metadata.config.evaluation:
        return "baseline evaluator settings differ"
    if isinstance(current, RunResult) and isinstance(baseline, RunResult):
        if current.per_query.keys() != baseline.per_query.keys():
            return "baseline scored query IDs differ"
    if isinstance(current, GenerationRunResult) and isinstance(
        baseline, GenerationRunResult
    ):
        coverage = {
            key: (item.deterministic.keys(), item.judged is not None)
            for key, item in current.per_query.items()
        }
        prior_coverage = {
            key: (item.deterministic.keys(), item.judged is not None)
            for key, item in baseline.per_query.items()
        }
        if coverage != prior_coverage:
            return "baseline generation score coverage differs"
    if isinstance(current, PerformanceRunResult) and isinstance(
        baseline, PerformanceRunResult
    ):
        if current.environment != baseline.environment:
            return "baseline benchmark environment differs"
    return None


def _check(
    path: str, limit: Threshold, scores: dict, previous: dict, mismatch: str | None
) -> ThresholdResult:
    value = _numeric_value(scores, path)
    baseline = _numeric_value(previous, path) if limit.requires_baseline else None
    problems = []
    if value is None:
        problems.append("metric unavailable")
    else:
        if limit.min is not None and value < limit.min:
            problems.append(f"value is below min {limit.min:g}")
        if limit.max is not None and value > limit.max:
            problems.append(f"value is above max {limit.max:g}")
        if limit.requires_baseline:
            if mismatch is not None:
                problems.append(mismatch)
            elif baseline is None:
                problems.append("baseline metric unavailable")
            else:
                delta = Decimal(str(value)) - Decimal(str(baseline))
                if limit.max_drop is not None and delta < -Decimal(str(limit.max_drop)):
                    problems.append(f"drop exceeds {limit.max_drop:g}")
                if limit.max_increase is not None and delta > Decimal(
                    str(limit.max_increase)
                ):
                    problems.append(f"increase exceeds {limit.max_increase:g}")
    return ThresholdResult(
        path=path,
        passed=not problems,
        detail="; ".join(problems) or "within configured limits",
        value=value,
        baseline=baseline,
    )


def _numeric_value(data: dict, path: str) -> int | float | None:
    value = data
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if type(value) is int or (type(value) is float and isfinite(value)):
        return value
    return None

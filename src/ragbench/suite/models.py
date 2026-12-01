"""Unified suite configuration and saved results."""

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import UUID4, BaseModel, Field, StringConstraints, model_validator

from ragbench.core.config import ExperimentConfig, PathText, _ConfigModel
from ragbench.evaluation.configured import EvaluatorRun

EvaluatorKind = Literal["retrieval", "generation", "performance", "robustness"]
MetricPath = Annotated[
    str, StringConstraints(pattern=r"^[a-zA-Z_0-9]+(\.[a-zA-Z_0-9]+)+$")
]
Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Threshold(_ConfigModel):
    min: Finite | None = None
    max: Finite | None = None
    max_drop: NonNegative | None = None
    max_increase: NonNegative | None = None

    @property
    def requires_baseline(self) -> bool:
        return self.max_drop is not None or self.max_increase is not None

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.min is None and self.max is None and not self.requires_baseline:
            raise ValueError("a threshold must declare at least one limit")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("min cannot exceed max")
        return self


class EvaluatorConfig(_ConfigModel):
    config: PathText
    thresholds: dict[MetricPath, Threshold] = Field(default_factory=dict)


class SuiteOutput(_ConfigModel):
    directory: PathText
    formats: Annotated[list[Literal["terminal", "json", "html"]], Field(min_length=1)]


class SuiteConfig(_ConfigModel):
    experiment: ExperimentConfig
    evaluators: Annotated[dict[EvaluatorKind, EvaluatorConfig], Field(min_length=1)]
    output: SuiteOutput
    baseline_run_id: str | None = None

    @model_validator(mode="after")
    def check_config(self) -> Self:
        if len(set(self.output.formats)) != len(self.output.formats):
            raise ValueError("output.formats must be unique")
        if self.baseline_run_id is None and any(
            limit.requires_baseline
            for evaluator in self.evaluators.values()
            for limit in evaluator.thresholds.values()
        ):
            raise ValueError("regression limits require baseline_run_id")
        return self


class ThresholdResult(BaseModel):
    path: str
    passed: bool
    detail: str
    value: int | float | None = None
    baseline: int | float | None = None


class EvaluatorResult(BaseModel):
    passed: bool
    config_path: Path
    result: EvaluatorRun | None = None
    error: str | None = None
    checks: list[ThresholdResult] = Field(default_factory=list)


class SuiteMetadata(BaseModel):
    run_id: UUID4
    config: SuiteConfig
    config_path: Path
    config_sha256: str
    ragbench_version: str
    started_at: datetime
    completed_at: datetime


class SuiteRunResult(BaseModel):
    metadata: SuiteMetadata
    evaluators: dict[EvaluatorKind, EvaluatorResult]
    passed: bool

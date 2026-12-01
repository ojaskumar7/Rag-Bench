"""Raw benchmark observations and reproducibility information."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragbench.performance.config import PerformanceSettings


class _ReportModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class Observation(_ReportModel):
    iteration: int
    query_id: str
    outcome: Literal["success", "timeout", "error"]
    elapsed_ms: float
    stage_ms: dict[str, float]
    message: str | None = None
    usage: dict[str, int | float] = Field(default_factory=dict)


class LatencySummary(_ReportModel):
    count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None


class UsageTotal(_ReportModel):
    total: int | float
    count: int


class PerformanceSummary(_ReportModel):
    elapsed_seconds: float
    requests: int
    successes: int
    timeouts: int
    errors: int
    timeout_rate: float
    error_rate: float
    requests_per_second: float
    successes_per_second: float
    latency: dict[str, LatencySummary]
    usage: dict[str, UsageTotal]


class Environment(BaseModel):
    python_version: str
    platform: str
    machine: str
    processor: str
    logical_cpus: int | None
    context: dict[str, str]


class PerformanceEvaluation(BaseModel):
    settings: PerformanceSettings
    environment: Environment
    warmup: list[Observation]
    observations: list[Observation]
    summary: PerformanceSummary

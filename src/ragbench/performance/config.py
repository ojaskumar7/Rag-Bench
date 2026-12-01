"""Workload configuration shared by the Python benchmark and CLI."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from ragbench.core.config import (
    ClassName,
    DatasetConfig,
    ExperimentConfig,
    ModuleName,
    OutputConfig,
    _ConfigModel,
)
from ragbench.core.models import PositiveInteger


class PerformanceSettings(_ConfigModel):
    type: Literal["performance"] = "performance"
    mode: Literal["retrieval", "generation", "end_to_end"]
    k: PositiveInteger = 5
    iterations: PositiveInteger = 10
    warmup_iterations: Annotated[int, Field(ge=0)] = 1
    concurrency: PositiveInteger = 1
    profile: Literal["steady", "burst"] = "steady"
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    environment: dict[str, str] = Field(default_factory=dict)


class AdapterConfig(_ConfigModel):
    module: ModuleName
    class_name: ClassName = Field(alias="class")


class PerformanceRunConfig(_ConfigModel):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    evaluation: PerformanceSettings
    output: OutputConfig
    retriever: AdapterConfig | None = None
    generator: AdapterConfig | None = None

    @model_validator(mode="after")
    def check_configuration(self) -> Self:
        mode = self.evaluation.mode
        if (self.retriever is not None) != (mode in ("retrieval", "end_to_end")):
            raise ValueError(
                f"retriever is required only for retrieval and end_to_end modes (mode={mode})"
            )
        if (self.generator is not None) != (mode in ("generation", "end_to_end")):
            raise ValueError(
                f"generator is required only for generation and end_to_end modes (mode={mode})"
            )
        if len(self.output.formats) != len(set(self.output.formats)):
            raise ValueError("output.formats must be unique")
        return self

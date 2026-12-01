"""Configuration for a generation run."""

from typing import Literal

from pydantic import Field

from ragbench.core.config import (
    ClassName,
    DatasetConfig,
    ExperimentConfig,
    ModuleName,
    OutputConfig,
    _ConfigModel,
)
from ragbench.generation.models import JudgeSettings


class GeneratorConfig(_ConfigModel):
    module: ModuleName
    class_name: ClassName = Field(alias="class")


class JudgeConfig(GeneratorConfig):
    settings: JudgeSettings


class GenerationConfig(_ConfigModel):
    type: Literal["generation"]
    judge: JudgeConfig | None = None


class GenerationRunConfig(_ConfigModel):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    generator: GeneratorConfig
    evaluation: GenerationConfig
    output: OutputConfig

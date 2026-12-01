"""Typed configuration for a retrieval evaluation."""

from pathlib import Path
from typing import Annotated, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from yaml import YAMLError

from ragbench.core.exceptions import ConfigError
from ragbench.core.models import NonBlankString, PositiveInteger

ConfigModel = TypeVar("ConfigModel", bound=BaseModel)

BUILTIN_METRICS = ("recall", "precision", "hit_rate", "mrr", "ndcg")
OutputFormat = Literal["terminal", "json"]
ModuleName = Annotated[
    str, StringConstraints(pattern=r"^[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)*$")
]
ClassName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z_]\w*$")]
PathText = Annotated[str, StringConstraints(pattern=r"^[^\x00]*[^\s\x00][^\x00]*$")]


class _ConfigModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ExperimentConfig(_ConfigModel):
    name: NonBlankString
    description: str | None = None


class DatasetConfig(_ConfigModel):
    path: PathText


class RetrieverConfig(_ConfigModel):
    adapter: Literal["custom"]
    module: ModuleName
    class_name: ClassName = Field(alias="class")
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None


class EvaluationConfig(_ConfigModel):
    type: Literal["retrieval"]
    k_values: Annotated[list[PositiveInteger], Field(min_length=1)]
    metrics: Annotated[list[ClassName], Field(min_length=1)]
    custom_metrics: dict[ClassName, ModuleName] = Field(default_factory=dict)
    include_tags: list[NonBlankString] = Field(default_factory=list)
    slice_by_tag: bool = False
    include_metadata: bool = False
    on_error: Literal["raise", "continue"] = "raise"


class OutputConfig(_ConfigModel):
    directory: PathText
    formats: Annotated[list[OutputFormat], Field(min_length=1)]


class RunConfig(_ConfigModel):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    retriever: RetrieverConfig
    evaluation: EvaluationConfig
    output: OutputConfig


def read_config(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, YAMLError, RecursionError, ValueError) as error:
        raise ConfigError(f"could not load config {str(path)!r}: {error}") from error


def validate_config(path: Path, data: object, model: type[ConfigModel]) -> ConfigModel:
    try:
        return model.model_validate(data)
    except ValidationError as error:
        details = "\n".join(
            f"  {'.'.join(map(str, issue['loc'])) or 'config'}: {issue['msg']}"
            for issue in error.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"invalid config {str(path)!r}\n{details}") from error


def load_run_config(path: Path) -> RunConfig:
    """Read safe YAML and validate it before importing any adapter."""
    return validate_retrieval_config(path, read_config(path))


def validate_retrieval_config(path: Path, data: object) -> RunConfig:
    config = validate_config(path, data, RunConfig)
    for field, values in (
        ("evaluation.k_values", config.evaluation.k_values),
        ("evaluation.metrics", config.evaluation.metrics),
        ("output.formats", config.output.formats),
        ("evaluation.include_tags", config.evaluation.include_tags),
    ):
        if len(values) != len(set(values)):
            raise ConfigError(f"invalid config {str(path)!r}: {field} must be unique")
    custom = config.evaluation.custom_metrics
    for name, reference in custom.items():
        if name in BUILTIN_METRICS or "." not in reference:
            raise ConfigError(
                f"invalid config {str(path)!r}: evaluation.custom_metrics.{name} "
                "must use a new name and a module.function reference"
            )
    for index, name in enumerate(config.evaluation.metrics):
        if name not in BUILTIN_METRICS and name not in custom:
            raise ConfigError(
                f"invalid config {str(path)!r}: evaluation.metrics.{index}: unknown metric {name!r}"
            )
    return config

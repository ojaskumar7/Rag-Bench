"""Typed configuration for a retrieval evaluation."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from yaml import YAMLError

from ragbench.core.exceptions import ConfigError
from ragbench.core.models import NonBlankString, PositiveInteger

MetricName = Literal["recall", "precision", "hit_rate", "mrr", "ndcg"]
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


class EvaluationConfig(_ConfigModel):
    type: Literal["retrieval"]
    k_values: Annotated[list[PositiveInteger], Field(min_length=1)]
    metrics: Annotated[list[MetricName], Field(min_length=1)]


class OutputConfig(_ConfigModel):
    directory: PathText
    formats: Annotated[list[OutputFormat], Field(min_length=1)]


class RunConfig(_ConfigModel):
    experiment: ExperimentConfig
    dataset: DatasetConfig
    retriever: RetrieverConfig
    evaluation: EvaluationConfig
    output: OutputConfig


def load_run_config(path: Path) -> RunConfig:
    """Read safe YAML and validate it before importing any adapter."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, YAMLError, RecursionError, ValueError) as error:
        raise ConfigError(f"could not load config {str(path)!r}: {error}") from error

    try:
        config = RunConfig.model_validate(data)
    except ValidationError as error:
        details = "\n".join(
            f"  {'.'.join(map(str, issue['loc'])) or 'config'}: {issue['msg']}"
            for issue in error.errors(include_input=False, include_url=False)
        )
        raise ConfigError(f"invalid config {str(path)!r}\n{details}") from error

    for field, values in (
        ("evaluation.k_values", config.evaluation.k_values),
        ("evaluation.metrics", config.evaluation.metrics),
        ("output.formats", config.output.formats),
    ):
        if len(values) != len(set(values)):
            raise ConfigError(f"invalid config {str(path)!r}: {field} must be unique")
    return config

"""Run-level results shared by the terminal and JSON reporters."""

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import UUID4, BaseModel, ConfigDict, Field, JsonValue

from ragbench.core.config import RunConfig
from ragbench.evaluators.retrieval.evaluator import ScoresByK


class ExperimentMetadata(BaseModel):
    run_id: UUID4
    config_path: Path
    dataset_path: Path
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    ragbench_version: str
    started_at: datetime
    completed_at: datetime
    aggregation: str = "macro"


class RunMetadata(ExperimentMetadata):
    config: RunConfig


class QueryFailure(BaseModel):
    kind: Literal["timeout", "retrieval"]
    message: str


class TagSlice(BaseModel):
    query_count: int
    aggregate: ScoresByK


class RunResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    metadata: RunMetadata
    per_query: dict[str, ScoresByK]
    aggregate: ScoresByK
    failures: dict[str, QueryFailure] = Field(default_factory=dict)
    skipped: dict[str, str] = Field(default_factory=dict)
    slices: dict[str, TagSlice] = Field(default_factory=dict)
    query_metadata: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)
    document_metadata: dict[str, dict[str, dict[str, JsonValue]]] = Field(
        default_factory=dict
    )

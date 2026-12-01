"""Run-level results shared by the terminal and JSON reporters."""

from datetime import datetime
from pathlib import Path

from pydantic import UUID4, BaseModel, ConfigDict

from ragbench.core.config import RunConfig
from ragbench.evaluators.retrieval.evaluator import ScoresByK


class RunMetadata(BaseModel):
    run_id: UUID4
    config: RunConfig
    config_path: Path
    dataset_path: Path
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    ragbench_version: str
    started_at: datetime
    completed_at: datetime
    aggregation: str = "macro"


class RunResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    metadata: RunMetadata
    per_query: dict[str, ScoresByK]
    aggregate: ScoresByK

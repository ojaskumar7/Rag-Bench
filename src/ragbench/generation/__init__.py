"""Public generation evaluation API."""

from ragbench.generation.dataset import load_generation_dataset
from ragbench.generation.evaluator import GenerationEvaluation, evaluate_generation
from ragbench.generation.interfaces import BaseGenerationJudge, BaseGenerator
from ragbench.generation.models import (
    Answer,
    ContextSource,
    GenerationDataset,
    GenerationSample,
    JudgeAssessment,
    JudgeSettings,
    Judgment,
)

__all__ = [
    "Answer",
    "BaseGenerationJudge",
    "BaseGenerator",
    "ContextSource",
    "GenerationDataset",
    "GenerationEvaluation",
    "GenerationSample",
    "JudgeAssessment",
    "JudgeSettings",
    "Judgment",
    "evaluate_generation",
    "load_generation_dataset",
]

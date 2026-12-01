"""Optional interfaces for generating and judging answers."""

from abc import ABC, abstractmethod

from ragbench.generation.models import (
    Answer,
    GenerationSample,
    JudgeAssessment,
    JudgeSettings,
)


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str) -> Answer:
        """Generate an answer without access to the dataset's reference labels."""


class BaseGenerationJudge(ABC):
    @abstractmethod
    def judge(
        self, sample: GenerationSample, output: Answer, settings: JudgeSettings
    ) -> JudgeAssessment:
        """Judge a generated answer using the reference labels and supplied context."""

"""Optional interfaces for generating and judging answers."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ragbench.core.models import RetrievedDocument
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

    def generate_with_timeout(self, query: str, timeout_seconds: float) -> Answer:
        """Enforce an adapter deadline and raise TimeoutError when it expires."""
        raise NotImplementedError("this adapter does not support generate_with_timeout")

    def generate_with_context(
        self,
        query: str,
        ranking: Sequence[RetrievedDocument],
        timeout_seconds: float | None = None,
    ) -> Answer:
        """Generate from the supplied ranking, enforcing the deadline when provided."""
        raise NotImplementedError("this adapter does not support generate_with_context")


class BaseGenerationJudge(ABC):
    @abstractmethod
    def judge(
        self, sample: GenerationSample, output: Answer, settings: JudgeSettings
    ) -> JudgeAssessment:
        """Judge a generated answer using the reference labels and supplied context."""

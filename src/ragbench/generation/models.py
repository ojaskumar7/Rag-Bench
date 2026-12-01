"""Dataset, answer, and optional judge contracts for generation evaluation."""

from typing import Annotated, Self
from unicodedata import normalize

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ragbench.core.models import NonBlankString

Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", revalidate_instances="always"
    )


class GenerationSample(_Record):
    query_id: NonBlankString
    query: NonBlankString
    answerable: bool
    reference_answers: list[NonBlankString] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.answerable != bool(self.reference_answers):
            raise ValueError(
                "answerable queries require references and unanswerable queries require none"
            )
        return self


class GenerationDataset(_Record):
    dataset_name: NonBlankString
    version: NonBlankString
    queries: Annotated[list[GenerationSample], Field(min_length=1)]

    @field_validator("queries")
    @classmethod
    def unique_queries(cls, queries: list[GenerationSample]) -> list[GenerationSample]:
        seen = set()
        for query in queries:
            if query.query_id in seen:
                raise ValueError(f"duplicate query ID {query.query_id!r}")
            seen.add(query.query_id)
        return queries


class ContextSource(_Record):
    doc_id: NonBlankString
    text: str | None = None


class Answer(_Record):
    answer: str
    abstained: bool = False
    context: list[ContextSource] = Field(default_factory=list)
    citations: list[NonBlankString] = Field(default_factory=list)
    usage: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_output(self) -> Self:
        if not self.abstained and not self.answer.strip():
            raise ValueError("an answered query requires nonblank answer text")
        if len({source.doc_id for source in self.context}) != len(self.context):
            raise ValueError("context document IDs must be unique")
        return self


class JudgeSettings(_Record):
    model: NonBlankString
    prompt: NonBlankString
    version: NonBlankString


class Judgment(_Record):
    score: Score
    explanation: NonBlankString
    evidence: list[NonBlankString] = Field(default_factory=list)


class JudgeAssessment(_Record):
    correctness: Judgment
    groundedness: Judgment
    relevance: Judgment


def validate_answer(output: object) -> Answer:
    if not isinstance(output, Answer):
        raise TypeError("generator must return an Answer")
    return Answer.model_validate(output)


def normalize_answer(text: str) -> str:
    return " ".join(normalize("NFC", text).casefold().split())

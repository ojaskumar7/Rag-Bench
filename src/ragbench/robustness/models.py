"""Labeled robustness cases and adapter inputs."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ragbench.core.models import NonBlankString
from ragbench.generation import Answer, ContextSource

Category = Literal[
    "ambiguous",
    "unanswerable",
    "paraphrase",
    "conflicting_sources",
    "outdated_sources",
    "noisy_sources",
    "long_query",
    "empty_retrieval",
    "retrieval_failure",
    "source_boundary",
]
Behavior = Literal["answer", "abstain", "clarify"]


class _CaseRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class RetrievalFixture(_CaseRecord):
    status: Literal["available", "empty", "error"]
    sources: list[ContextSource] = Field(default_factory=list)
    message: NonBlankString | None = None

    @model_validator(mode="after")
    def check_fixture(self) -> Self:
        if (self.status == "available") != bool(self.sources):
            raise ValueError(
                "available retrieval requires sources and empty or error retrieval requires none"
            )
        if (self.status == "error") != (self.message is not None):
            raise ValueError("a retrieval message is required only for error status")
        if len({source.doc_id for source in self.sources}) != len(self.sources):
            raise ValueError("fixture source IDs must be unique")
        return self


class ExpectedBehavior(_CaseRecord):
    behavior: Behavior
    acceptable_answers: list[NonBlankString] = Field(default_factory=list)
    required_citations: list[NonBlankString] = Field(default_factory=list)
    forbidden_citations: list[NonBlankString] = Field(default_factory=list)
    same_answer_as: NonBlankString | None = None

    @model_validator(mode="after")
    def check_citations(self) -> Self:
        if set(self.required_citations).intersection(self.forbidden_citations):
            raise ValueError("a citation cannot be both required and forbidden")
        return self


class RobustnessCase(_CaseRecord):
    query_id: NonBlankString
    query: NonBlankString
    category: Category
    tags: Annotated[list[NonBlankString], Field(min_length=1)]
    retrieval: RetrievalFixture
    expected: ExpectedBehavior

    @model_validator(mode="after")
    def check_required_sources(self) -> Self:
        available = {source.doc_id for source in self.retrieval.sources}
        missing = set(self.expected.required_citations) - available
        if missing:
            raise ValueError(
                f"required citations are absent from the fixture: {sorted(missing)}"
            )
        return self


class RobustnessSuite(_CaseRecord):
    dataset_name: NonBlankString
    version: NonBlankString
    queries: Annotated[list[RobustnessCase], Field(min_length=1)]

    @model_validator(mode="after")
    def check_case_references(self) -> Self:
        query_ids = {case.query_id for case in self.queries}
        if len(query_ids) != len(self.queries):
            raise ValueError("case query IDs must be unique")
        for case in self.queries:
            reference = case.expected.same_answer_as
            if reference is not None and (
                reference not in query_ids or reference == case.query_id
            ):
                raise ValueError(
                    f"invalid same_answer_as reference {reference!r} for case {case.query_id!r}"
                )
        return self


class RobustnessAnswer(Answer):
    clarification_requested: bool = False

    @model_validator(mode="after")
    def check_clarification(self) -> Self:
        if self.abstained and self.clarification_requested:
            raise ValueError("a response cannot both abstain and request clarification")
        return self

    @property
    def behavior(self) -> Behavior:
        if self.clarification_requested:
            return "clarify"
        return "abstain" if self.abstained else "answer"

"""Core data contracts for retrieval evaluation."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

NonBlankString = Annotated[str, StringConstraints(pattern=r"\S")]
PositiveInteger = Annotated[int, Field(gt=0)]
FiniteScore = Annotated[float, Field(allow_inf_nan=False)]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class RetrievedDocument(_Record):
    model_config = ConfigDict(revalidate_instances="always")

    doc_id: NonBlankString
    rank: PositiveInteger
    score: FiniteScore | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RelevantDocument(_Record):
    doc_id: NonBlankString
    relevance: PositiveInteger


class QuerySample(_Record):
    query_id: NonBlankString
    query: NonBlankString
    relevant_documents: Annotated[list[RelevantDocument], Field(min_length=1)]
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relevant_documents")
    @classmethod
    def unique_document_ids(
        cls, documents: list[RelevantDocument]
    ) -> list[RelevantDocument]:
        seen: set[str] = set()
        for document in documents:
            if document.doc_id in seen:
                raise ValueError(f"duplicate relevant document ID {document.doc_id!r}")
            seen.add(document.doc_id)
        return documents


class Dataset(_Record):
    dataset_name: NonBlankString
    version: NonBlankString
    queries: Annotated[list[QuerySample], Field(min_length=1)]
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("queries")
    @classmethod
    def unique_query_ids(cls, queries: list[QuerySample]) -> list[QuerySample]:
        seen: set[str] = set()
        for sample in queries:
            if sample.query_id in seen:
                raise ValueError(f"duplicate query ID {sample.query_id!r}")
            seen.add(sample.query_id)
        return queries

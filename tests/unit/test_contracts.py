import json

import pytest
from pydantic import ValidationError

from examples.basic_retriever import SAMPLE_DATASET, ExampleRetriever
from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import Dataset, RelevantDocument, RetrievedDocument


def test_sample_dataset_round_trip():
    dataset = Dataset.model_validate_json(SAMPLE_DATASET.read_bytes())
    assert dataset.queries[0].relevant_documents[0].relevance == 2
    assert Dataset.model_validate_json(dataset.model_dump_json()) == dataset


@pytest.mark.parametrize(
    ("model", "fields", "error_field"),
    [
        (RetrievedDocument, {"doc_id": " \t", "rank": 1}, "doc_id"),
        (RetrievedDocument, {"doc_id": 123, "rank": 1}, "doc_id"),
        (RetrievedDocument, {"doc_id": "doc_101", "rank": 0}, "rank"),
        (RetrievedDocument, {"doc_id": "doc_101", "rank": True}, "rank"),
        (
            RetrievedDocument,
            {"doc_id": "doc_101", "rank": 1, "score": float("inf")},
            "score",
        ),
        (RelevantDocument, {"doc_id": "doc_101", "relevance": 0}, "relevance"),
        (RelevantDocument, {"doc_id": "doc_101", "relevance": "1"}, "relevance"),
        (RelevantDocument, {"doc_id": "doc_101"}, "relevance"),
    ],
)
def test_document_validation(model, fields, error_field):
    with pytest.raises(ValidationError) as error:
        model.model_validate(fields)

    assert error.value.errors()[0]["loc"] == (error_field,)


@pytest.mark.parametrize("field", ["query_id", "query", "relevant_documents"])
def test_invalid_query_records_include_field_path(field):
    dataset = json.loads(SAMPLE_DATASET.read_bytes())
    dataset["queries"][0][field] = [] if field == "relevant_documents" else " "

    with pytest.raises(ValidationError) as error:
        Dataset.model_validate(dataset)

    assert error.value.errors()[0]["loc"] == ("queries", 0, field)


def test_duplicate_query_ids_are_rejected():
    dataset = json.loads(SAMPLE_DATASET.read_bytes())
    dataset["queries"].append(dataset["queries"][0])

    with pytest.raises(ValidationError, match="duplicate query ID 'q001'"):
        Dataset.model_validate(dataset)


def test_duplicate_relevant_document_ids_are_rejected():
    dataset = json.loads(SAMPLE_DATASET.read_bytes())
    documents = dataset["queries"][0]["relevant_documents"]
    documents.append(documents[0])

    with pytest.raises(
        ValidationError, match="duplicate relevant document ID 'doc_101'"
    ):
        Dataset.model_validate(dataset)


def test_retriever_contract():
    with pytest.raises(TypeError):
        BaseRetriever()

    dataset = Dataset.model_validate_json(SAMPLE_DATASET.read_bytes())
    retriever = ExampleRetriever()
    query = dataset.queries[0].query

    assert retriever.retrieve(query, k=1) == [
        RetrievedDocument(doc_id="doc_101", rank=1)
    ]
    assert retriever.retrieve(query, k=5) == [
        RetrievedDocument(doc_id="doc_101", rank=1),
        RetrievedDocument(doc_id="doc_205", rank=2),
    ]
    assert retriever.retrieve("unknown query", k=1) == []

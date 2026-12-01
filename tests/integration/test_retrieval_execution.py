from unittest.mock import Mock, call

import pytest

from examples.basic_retriever import SAMPLE_DATASET, ExampleRetriever
from examples.custom_adapter import SearchAdapter
from ragbench.core.exceptions import RetrievalError
from ragbench.core.models import Dataset, QuerySample, RetrievedDocument
from ragbench.datasets import load_dataset
from ragbench.evaluation import run_retrieval


@pytest.fixture
def dataset() -> Dataset:
    sample = load_dataset(SAMPLE_DATASET)
    return Dataset(
        dataset_name=sample.dataset_name,
        version=sample.version,
        queries=[
            sample.queries[0],
            QuerySample(
                query_id="q002",
                query="An unknown query",
                relevant_documents=sample.queries[0].relevant_documents,
            ),
        ],
    )


def test_run_dataset_with_example_retriever(dataset):
    assert run_retrieval(dataset, ExampleRetriever(), k=1) == {
        "q001": [RetrievedDocument(doc_id="doc_101", rank=1)],
        "q002": [],
    }


def test_custom_adapter_receives_all_queries_and_preserves_order(dataset):
    search = Mock(side_effect=[["doc_205", "doc_101"], []])

    rankings = run_retrieval(dataset, SearchAdapter(search), k=2)

    assert search.call_args_list == [
        call(sample.query, 2) for sample in dataset.queries
    ]
    assert list(rankings) == ["q001", "q002"]
    assert [(doc.doc_id, doc.rank) for doc in rankings["q001"]] == [
        ("doc_205", 1),
        ("doc_101", 2),
    ]


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_does_not_invoke_adapter(dataset, k):
    search = Mock()

    with pytest.raises(ValueError, match="k must be a positive integer"):
        run_retrieval(dataset, SearchAdapter(search), k)

    search.assert_not_called()


@pytest.mark.parametrize(
    ("results", "diagnostic"),
    [
        (None, "must return a list"),
        ([{"doc_id": "doc_101", "rank": 1}], "position 1 must be a RetrievedDocument"),
        ([None, None, None], "3 results for k=2"),
        ([RetrievedDocument(doc_id="doc_101", rank=2)], "position 1 has rank 2"),
        ([RetrievedDocument.model_construct(doc_id="", rank=1)], "position 1, doc_id"),
        (
            [
                RetrievedDocument(doc_id="doc_101", rank=1),
                RetrievedDocument(doc_id="doc_101", rank=2),
            ],
            "duplicate document ID 'doc_101'",
        ),
    ],
)
def test_invalid_output_reports_query_and_stops(dataset, results, diagnostic):
    adapter = Mock()
    adapter.retrieve.return_value = results

    with pytest.raises(RetrievalError, match=diagnostic) as error:
        run_retrieval(dataset, adapter, k=2)

    assert error.value.query_id == "q001"
    adapter.retrieve.assert_called_once_with(dataset.queries[0].query, 2)


def test_adapter_exception_preserves_cause_and_failing_query(dataset):
    cause = TimeoutError("search timed out")
    search = Mock(side_effect=[["doc_101"], cause])

    with pytest.raises(RetrievalError, match="TimeoutError: search timed out") as error:
        run_retrieval(dataset, SearchAdapter(search), k=2)

    assert error.value.query_id == "q002"
    assert error.value.__cause__ is cause

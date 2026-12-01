import pytest

from examples.basic_retriever import SAMPLE_DATASET
from examples.custom_adapter import SearchAdapter
from ragbench.core.models import (
    Dataset,
    QuerySample,
    RelevantDocument,
    RetrievedDocument,
)
from ragbench.datasets import load_dataset
from ragbench.evaluation import run_retrieval
from ragbench.evaluators.retrieval import evaluate_retrieval


def test_per_query_and_macro_scores_at_multiple_cutoffs():
    dataset = load_dataset(SAMPLE_DATASET)
    dataset = Dataset(
        dataset_name=dataset.dataset_name,
        version=dataset.version,
        queries=[
            dataset.queries[0],
            QuerySample(
                query_id="q002",
                query="Find a different document",
                relevant_documents=[RelevantDocument(doc_id="doc_other", relevance=1)],
            ),
        ],
    )
    first_query = dataset.queries[0].query
    adapter = SearchAdapter(
        lambda query, k: ["doc_205", "doc_101"][:k] if query == first_query else []
    )

    result = evaluate_retrieval(dataset, run_retrieval(dataset, adapter, 3), [1, 3])

    assert result.per_query["q001"][1] == pytest.approx(
        {"recall": 0.5, "precision": 1, "hit_rate": 1, "mrr": 1, "ndcg": 1 / 3}
    )
    assert result.per_query["q001"][3]["precision"] == pytest.approx(2 / 3)
    assert result.per_query["q001"][3]["recall"] == 1
    assert set(result.per_query["q002"][1].values()) == {0.0}
    assert set(result.per_query["q002"][3].values()) == {0.0}
    assert result.aggregate[1] == pytest.approx(
        {"recall": 0.25, "precision": 0.5, "hit_rate": 0.5, "mrr": 0.5, "ndcg": 1 / 6}
    )
    assert result.aggregate[3]["precision"] == pytest.approx(1 / 3)
    assert result.aggregate[3]["recall"] == 0.5


def test_scoring_uses_ranking_order_with_tied_native_scores():
    dataset = load_dataset(SAMPLE_DATASET)
    ranking = [
        RetrievedDocument(doc_id="unjudged", rank=1, score=0.5),
        RetrievedDocument(doc_id="doc_101", rank=2, score=0.5),
    ]

    result = evaluate_retrieval(dataset, {"q001": ranking}, [1, 2])

    assert result.per_query["q001"][1]["hit_rate"] == 0
    assert result.per_query["q001"][2]["mrr"] == 0.5


@pytest.mark.parametrize("k_values", [[], [0], [True], [1.5], [1, 1]])
def test_invalid_cutoffs_are_rejected(k_values):
    with pytest.raises(ValueError, match="k_values"):
        evaluate_retrieval(load_dataset(SAMPLE_DATASET), {"q001": []}, k_values)


def test_rankings_must_match_dataset_queries():
    with pytest.raises(
        ValueError, match=r"missing: \['q001'\], unexpected: \['other'\]"
    ):
        evaluate_retrieval(load_dataset(SAMPLE_DATASET), {"other": []}, [1])

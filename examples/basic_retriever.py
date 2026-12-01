"""Run a deterministic retriever against the sample dataset."""

from pathlib import Path

from ragbench.adapters.example import ExampleRetriever
from ragbench.datasets import load_dataset
from ragbench.evaluation import run_retrieval

SAMPLE_DATASET = (
    Path(__file__).resolve().parents[1] / "datasets" / "sample-retrieval.json"
)


if __name__ == "__main__":
    dataset = load_dataset(SAMPLE_DATASET)
    retriever = ExampleRetriever()
    for query_id, ranking in run_retrieval(dataset, retriever, k=2).items():
        print(query_id)
        for document in ranking:
            print(f"  {document.rank}. {document.doc_id}")

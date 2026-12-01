"""Run a deterministic retriever against the sample dataset."""

from pathlib import Path

from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import RetrievedDocument
from ragbench.datasets import load_dataset
from ragbench.evaluation import run_retrieval

SAMPLE_DATASET = (
    Path(__file__).resolve().parents[1] / "datasets" / "sample-retrieval.json"
)


class ExampleRetriever(BaseRetriever):
    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        if query != "What is retrieval augmented generation?":
            return []

        document_ids = ["doc_101", "doc_205"]
        return [
            RetrievedDocument(doc_id=doc_id, rank=rank)
            for rank, doc_id in enumerate(document_ids[:k], start=1)
        ]


if __name__ == "__main__":
    dataset = load_dataset(SAMPLE_DATASET)
    retriever = ExampleRetriever()
    for query_id, ranking in run_retrieval(dataset, retriever, k=2).items():
        print(query_id)
        for document in ranking:
            print(f"  {document.rank}. {document.doc_id}")

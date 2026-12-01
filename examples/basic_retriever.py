"""Run a deterministic retriever against one query from the sample dataset."""

from pathlib import Path

from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import RetrievedDocument
from ragbench.datasets import load_dataset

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
    for document in retriever.retrieve(dataset.queries[0].query, k=2):
        print(f"{document.rank}. {document.doc_id}")

"""Deterministic adapter for the sample retrieval dataset."""

from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import RetrievedDocument


class ExampleRetriever(BaseRetriever):
    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        if query != "What is retrieval augmented generation?":
            return []

        document_ids = ["doc_101", "doc_205"]
        return [
            RetrievedDocument(doc_id=doc_id, rank=rank)
            for rank, doc_id in enumerate(document_ids[:k], start=1)
        ]

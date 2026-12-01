"""Adapt a search callable that returns document IDs in ranking order."""

from collections.abc import Callable

from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import RetrievedDocument


class SearchAdapter(BaseRetriever):
    def __init__(self, search: Callable[[str, int], list[str]]) -> None:
        self.search = search

    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        return [
            RetrievedDocument(doc_id=doc_id, rank=rank)
            for rank, doc_id in enumerate(self.search(query, k), start=1)
        ]

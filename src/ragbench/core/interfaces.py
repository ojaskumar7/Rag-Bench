"""Interfaces implemented by external integrations."""

from abc import ABC, abstractmethod

from ragbench.core.models import RetrievedDocument


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        """Return up to k unique documents in best-to-worst order with one-based ranks."""

    def retrieve_with_timeout(
        self, query: str, k: int, timeout_seconds: float
    ) -> list[RetrievedDocument]:
        """Enforce the timeout in the adapter and raise TimeoutError when it expires."""
        raise NotImplementedError("this adapter does not support retrieve_with_timeout")

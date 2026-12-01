"""Public exception base for library operations."""


class RAGBenchError(Exception):
    """Base exception for errors raised by RAGBench services."""


class DatasetError(RAGBenchError):
    """A dataset file could not be read, parsed, or validated."""


class RetrievalError(RAGBenchError):
    """An adapter failed or returned an invalid ranking for a query."""

    def __init__(self, query_id: str, detail: str) -> None:
        self.query_id = query_id
        super().__init__(f"query {query_id!r}: {detail}")


class ConfigError(RAGBenchError):
    """The experiment configuration could not be loaded or applied."""


class ReportError(RAGBenchError):
    """An evaluation report could not be saved."""


class MetricError(RAGBenchError):
    """A custom metric failed to return a valid score."""


class GenerationError(RAGBenchError):
    """A generator or judge failed for a dataset query."""

"""Public exception base for library operations."""


class RAGBenchError(Exception):
    """Base exception for errors raised by RAGBench services."""


class DatasetError(RAGBenchError):
    """A dataset file could not be read, parsed, or validated."""

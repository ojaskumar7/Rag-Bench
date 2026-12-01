"""Execute a dataset through a retriever and validate each ranking."""

from pydantic import ValidationError

from ragbench.core.exceptions import RetrievalError
from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import Dataset, QuerySample, RetrievedDocument


def run_retrieval(
    dataset: Dataset, retriever: BaseRetriever, k: int
) -> dict[str, list[RetrievedDocument]]:
    """Return rankings by query ID, or raise RetrievalError on the first failure."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    rankings: dict[str, list[RetrievedDocument]] = {}
    for sample in dataset.queries:
        rankings[sample.query_id] = retrieve_query(sample, retriever, k)
    return rankings


def retrieve_query(
    sample: QuerySample,
    retriever: BaseRetriever,
    k: int,
    timeout_seconds: float | None = None,
) -> list[RetrievedDocument]:
    try:
        if timeout_seconds is None:
            results = retriever.retrieve(sample.query, k)
        else:
            results = retriever.retrieve_with_timeout(sample.query, k, timeout_seconds)
    except Exception as error:
        raise RetrievalError(
            sample.query_id, f"adapter raised {type(error).__name__}: {error}"
        ) from error

    try:
        return _validate_ranking(results, k)
    except ValueError as error:
        raise RetrievalError(sample.query_id, str(error)) from error


def _validate_ranking(results: object, k: int) -> list[RetrievedDocument]:
    if not isinstance(results, list):
        raise ValueError("adapter must return a list of RetrievedDocument objects")
    if len(results) > k:
        raise ValueError(f"adapter returned {len(results)} results for k={k}")

    ranking: list[RetrievedDocument] = []
    seen: set[str] = set()
    for rank, result in enumerate(results, start=1):
        if not isinstance(result, RetrievedDocument):
            raise ValueError(f"result at position {rank} must be a RetrievedDocument")

        try:
            document = RetrievedDocument.model_validate(result)
        except ValidationError as error:
            detail = error.errors(include_input=False, include_url=False)[0]
            field = ".".join(map(str, detail["loc"]))
            raise ValueError(
                f"result at position {rank}, {field}: {detail['msg']}"
            ) from error

        if document.rank != rank:
            raise ValueError(f"result at position {rank} has rank {document.rank}")
        if document.doc_id in seen:
            raise ValueError(f"duplicate document ID {document.doc_id!r}")
        seen.add(document.doc_id)
        ranking.append(document)

    return ranking

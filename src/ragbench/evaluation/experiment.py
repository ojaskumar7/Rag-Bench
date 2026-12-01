"""Run a configured retrieval experiment."""

from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from ragbench.core.config import RetrieverConfig, load_run_config
from ragbench.core.exceptions import ConfigError, RetrievalError
from ragbench.core.interfaces import BaseRetriever
from ragbench.core.models import QuerySample, RetrievedDocument
from ragbench.datasets.loader import load_dataset_with_hash
from ragbench.evaluation.result import QueryFailure, RunMetadata, RunResult, TagSlice
from ragbench.evaluation.runner import retrieve_query
from ragbench.evaluators.retrieval.evaluator import (
    RetrievalEvaluation,
    RetrievalMetric,
    evaluate_retrieval,
    macro_average,
)


def run_experiment(config_path: str | Path) -> RunResult:
    """Load a trusted config, run its adapter, and build a retrieval result."""
    started_at = datetime.now(UTC)
    config_path = Path(config_path).absolute()
    config = load_run_config(config_path)
    dataset_path = config_path.parent / config.dataset.path
    dataset, dataset_sha256 = load_dataset_with_hash(dataset_path)
    retriever = _load_adapter(config.retriever)
    timeout = config.retriever.timeout_seconds
    if (
        timeout is not None
        and type(retriever).retrieve_with_timeout is BaseRetriever.retrieve_with_timeout
    ):
        raise ConfigError(
            "timeout_seconds requires an adapter implementing retrieve_with_timeout"
        )

    evaluation = config.evaluation
    custom_metrics = _load_metrics(evaluation.metrics, evaluation.custom_metrics)
    required_tags = set(evaluation.include_tags)
    rankings: dict[str, list[RetrievedDocument]] = {}
    failures: dict[str, QueryFailure] = {}
    skipped: dict[str, str] = {}
    scored: list[QuerySample] = []
    k = max(evaluation.k_values)
    for sample in dataset.queries:
        query_id = sample.query_id
        if required_tags and required_tags.isdisjoint(sample.tags):
            skipped[query_id] = "no matching include_tags"
            continue
        try:
            rankings[query_id] = retrieve_query(sample, retriever, k, timeout)
        except RetrievalError as error:
            if evaluation.on_error == "raise":
                raise
            kind = (
                "timeout" if isinstance(error.__cause__, TimeoutError) else "retrieval"
            )
            failures[query_id] = QueryFailure(kind=kind, message=str(error))
        else:
            scored.append(sample)

    scores = RetrievalEvaluation(per_query={}, aggregate={})
    if scored:
        scores = evaluate_retrieval(
            dataset.model_copy(update={"queries": scored}),
            rankings,
            evaluation.k_values,
            metrics=evaluation.metrics,
            custom_metrics=custom_metrics,
        )

    slices = _tag_slices(scored, scores) if evaluation.slice_by_tag else {}
    query_metadata = {}
    document_metadata = {}
    if evaluation.include_metadata:
        query_metadata = {
            sample.query_id: sample.metadata
            for sample in dataset.queries
            if sample.metadata
        }
        document_metadata = {
            query_id: {doc.doc_id: doc.metadata for doc in ranking if doc.metadata}
            for query_id, ranking in rankings.items()
            if any(doc.metadata for doc in ranking)
        }

    try:
        return RunResult(
            metadata=RunMetadata(
                run_id=uuid4(),
                config=config,
                config_path=config_path,
                dataset_path=dataset_path,
                dataset_name=dataset.dataset_name,
                dataset_version=dataset.version,
                dataset_sha256=dataset_sha256,
                ragbench_version=version("ragbench"),
                started_at=started_at,
                completed_at=datetime.now(UTC),
            ),
            per_query=scores.per_query,
            aggregate=scores.aggregate,
            failures=failures,
            skipped=skipped,
            slices=slices,
            query_metadata=query_metadata,
            document_metadata=document_metadata,
        )
    except ValidationError as error:
        issue = error.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, issue["loc"]))
        raise ConfigError(f"invalid report data at {field}: {issue['msg']}") from error


def _tag_slices(
    samples: list[QuerySample], scores: RetrievalEvaluation
) -> dict[str, TagSlice]:
    query_ids_by_tag: dict[str, list[str]] = {}
    for sample in samples:
        for tag in dict.fromkeys(sample.tags):
            query_ids_by_tag.setdefault(tag, []).append(sample.query_id)
    return {
        tag: TagSlice(
            query_count=len(query_ids),
            aggregate=macro_average(
                {query_id: scores.per_query[query_id] for query_id in query_ids}
            ),
        )
        for tag, query_ids in query_ids_by_tag.items()
    }


def _load_metrics(
    names: list[str], references: dict[str, str]
) -> dict[str, RetrievalMetric]:
    metrics: dict[str, RetrievalMetric] = {}
    for name in names:
        if name not in references:
            continue
        reference = references[name]
        module, attribute = reference.rsplit(".", 1)
        try:
            metric = getattr(import_module(module), attribute)
            if not callable(metric):
                raise TypeError("custom metric must be callable")
        except Exception as error:
            raise ConfigError(
                f"could not load metric {name!r} from {reference!r}: {error}"
            ) from error
        metrics[name] = metric
    return metrics


def _load_adapter(config: RetrieverConfig) -> BaseRetriever:
    identity = f"{config.module}.{config.class_name}"
    try:
        adapter_class = getattr(import_module(config.module), config.class_name)
        if not isinstance(adapter_class, type) or not issubclass(
            adapter_class, BaseRetriever
        ):
            raise TypeError("adapter class must inherit BaseRetriever")
        return adapter_class()
    except Exception as error:
        raise ConfigError(
            f"could not initialize adapter {identity!r}: {type(error).__name__}: {error}"
        ) from error

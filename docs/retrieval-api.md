# Retrieval v1 API and extensions

Import the supported Python API from `ragbench`.

| Import | Purpose |
| --- | --- |
| `BaseRetriever`, `RetrievedDocument` | Implement an adapter and return standardized results |
| `Dataset`, `QuerySample`, `RelevantDocument` | Model evaluation datasets |
| `load_dataset` | Validate and load a JSON dataset |
| `run_retrieval` | Collect validated rankings, failing on the first retrieval error |
| `evaluate_retrieval`, `RetrievalMetric`, `RetrievalEvaluation` | Score rankings, register metrics, and read scores |
| `run_experiment`, `RunResult` | Run a YAML-configured evaluation and inspect its result |
| `RAGBenchError`, `ConfigError`, `DatasetError`, `RetrievalError`, `MetricError`, `ReportError` | Handle library and report failures |

## Adapters and timeouts

Subclass `BaseRetriever` and implement `retrieve(query, k)`. Return up to `k`
unique `RetrievedDocument` records with contiguous, one-based ranks in
best-to-worst order. Use the dataset's document identifiers. An empty ranking
is valid and contributes zero to the built-in metrics. For YAML-configured
runs, make the class importable and constructible without arguments.

An adapter may also implement `retrieve_with_timeout(query, k, timeout_seconds)`.
Set `retriever.timeout_seconds` to a finite positive number to use this method.
The adapter owns its deadline and cancellation, and raises `TimeoutError` when
the search expires. The runner rejects a timeout configuration for adapters
that lack this method. With no timeout configured, the runner calls `retrieve`.

For a working integration, run `python examples/sqlite_retriever.py`. It builds
and queries a SQLite FTS5 index using BM25 and translates matches into ranked
documents. This example requires a Python build with SQLite FTS5. SQLite's BM25
score is lower-is-better, and the evaluator uses the rank supplied by the adapter.

## Configuring retrieval v1

These options extend the [sample config](../configs/example-retrieval.yaml).

```yaml
evaluation:
  type: retrieval
  k_values: [1, 3]
  metrics: [recall, coverage]
  custom_metrics:
    coverage: my_project.metrics.coverage
  include_tags: [faq, onboarding]
  slice_by_tag: true
  include_metadata: true
  on_error: continue
```

- `include_tags` selects queries with any listed tag. An empty or omitted list
  selects every query. Filtered query IDs appear in `skipped`.
- `slice_by_tag` adds a macro average and scored query count for each tag on a
  scored query. A query can contribute to multiple tag slices.
- `include_metadata` copies nonempty query metadata into `query_metadata` and
  nonempty retrieved-document metadata into `document_metadata`, keyed by
  query ID and document ID. This option defaults to false. Exported metadata
  must be JSON-compatible.
- `on_error` defaults to `raise`. Set it to `continue` to record failed query
  IDs and diagnostics in `failures` and keep processing. Aggregates and slices
  use scored queries. If every attempted retrieval fails, the CLI can save
  the report and exits with status `1`. A run with every query filtered out has
  an empty aggregate and exits with status `0`.

Regression checks compare matched scored query IDs and matched dataset
contents. A custom metric's configured function reference must also match for
its score decrease to count as a regression. Differences and paired score
deltas remain visible.

## Registering custom metrics

Write an importable function accepting a `QuerySample`, a read-only ranking
prefix, and the requested integer cutoff. Return a finite score from 0 to 1,
where higher is better. The cutoff can exceed the number of returned results.

```python
from collections.abc import Sequence
from ragbench import QuerySample, RetrievedDocument

def coverage(
    sample: QuerySample, ranking: Sequence[RetrievedDocument], k: int
) -> float:
    return len(ranking) / k
```

Register the function in trusted YAML using `custom_metrics` as above, or pass
`custom_metrics={"coverage": coverage}` and `metrics=["recall", "coverage"]`
to `evaluate_retrieval`. Each registration belongs to one evaluation.
Registration names must be unique and cannot shadow built-in metrics. A
metric exception or invalid score aborts the evaluation with the metric name,
query ID, and cutoff.

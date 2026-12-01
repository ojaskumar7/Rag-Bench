# Architecture and retrieval contract

The first release evaluates retrieval quality in a local Python library and CLI. Users connect an existing retriever through an adapter. Generation, performance, and robustness evaluation are later milestones.

The CLI delegates to the library runner. The runner validates the configuration and dataset, calls the retriever adapter, and passes standardized rankings to the retrieval evaluator. The evaluator computes per-query scores and macro averages. Terminal and JSON reporters consume the run results. Run metadata identifies the dataset, configuration, and software versions.

Use the `src/ragbench/` package layout described in `plan.md`. Keep contracts in `core`, integrations in `adapters`, loaders in `datasets`, metric logic in `evaluators/retrieval`, orchestration in `evaluation`, and output in `reporting`. Keep tests under `tests/` and external adapter examples under `examples/`. Evaluators depend on core contracts and standardized rankings. Vendor-specific dependencies belong in optional adapters.

## Connecting a retriever

Implement `BaseRetriever` with the synchronous signature `retrieve(self, query: str, k: int) -> list[RetrievedDocument]`. Pass the adapter instance to `ragbench.evaluation.run_retrieval(dataset, retriever, k)`. The runner supplies each sample's query text and the requested positive integer `k`. It returns a dictionary of rankings keyed by query ID in dataset order.

- Return zero to `k` results in best-to-worst order. Ranks are contiguous and start at 1.
- Use a unique, stable `doc_id` per result. The ID must match the exact ID used in the dataset.
- A `RetrievedDocument` has `doc_id`, a positive integer `rank`, an optional finite numeric `score`, and optional `metadata` with string keys. Document the score's meaning and direction if the adapter supplies it. Metrics use the returned order.
- An empty list is a valid ranking. On the first adapter failure or invalid ranking, the runner raises `ragbench.core.exceptions.RetrievalError` and stops. The error exposes `query_id`, includes a diagnostic, and preserves the original adapter exception as its cause.

For the dataset example, an adapter that finds `doc_101` first can return `[RetrievedDocument(doc_id="doc_101", rank=1)]` for any positive `k`.

The [custom adapter example](../examples/custom_adapter.py) shows how to turn a search function's ordered document IDs into `RetrievedDocument` records. Keep this translation inside the adapter so the runner can use the same contract for different search backends.

## Configured experiments

`ragbench.evaluation.experiment.run_experiment(config_path)` validates YAML, loads the dataset, imports and constructs the adapter, and runs retrieval once at the largest cutoff. It returns a `RunResult` with the configured metrics and metadata, including a UUID, the config and adapter, dataset identity and SHA-256 of the evaluated file bytes, package version, and UTC timestamps. The CLI uses that result to render terminal output or write JSON according to the config. JSON uses string keys for cutoffs.

The file store reserves a new directory for each saved UUID and publishes `report.json` atomically. Reopening a run reads its saved scores and config without importing the adapter or reopening the dataset. A comparison reports shared metrics at matching cutoffs and identifies scores present in only one run. Regression checks use unrounded scores and require matching dataset hashes, scored query IDs, and metric definitions.

## Retrieval scoring

Call `ragbench.evaluators.retrieval.evaluate_retrieval(dataset, rankings, k_values)` with the validated rankings returned by `run_retrieval()`. Request `max(k_values)` from the retriever to cover all cutoffs in one pass. Supply distinct positive cutoffs and a ranking for every query. Results expose `per_query[query_id][k][metric]` and `aggregate[k][metric]`. Metric names are `recall`, `precision`, `hit_rate`, `mrr`, and `ndcg`.

Compute each metric for every configured positive `K`, using at most the first `K` results. Let `hits` be the number of returned IDs in that prefix with a positive ground-truth grade.

| Metric | Calculation per query |
| --- | --- |
| Recall@K | `hits / number of relevant IDs` |
| Precision@K | `hits / K`, including for short result lists |
| Hit Rate@K | `1` if `hits > 0`, otherwise `0` |
| MRR@K | `1 / rank of the first relevant result` within the prefix, or `0` if there is no hit |
| nDCG@K | `DCG@K / IDCG@K`. DCG sums `(2^grade - 1) / log2(rank + 1)` over returned results in the prefix. Unjudged IDs have grade zero. IDCG applies the same formula to ground-truth grades in descending order, truncated at K. |

Missing relevant documents contribute no hits. Score ties follow the returned order. Duplicate result IDs invalidate the ranking. A valid empty ranking scores zero on every metric. Each aggregate is the arithmetic mean of valid per-query scores for the same metric and cutoff. A run with no valid scores has no aggregate score for that metric. Report failed queries with diagnostics. Use hand-calculated cases to verify the formulas at the metrics checkpoint.

The [retrieval v1 API](retrieval-api.md) documents tag filters and slices, opt-in metadata, adapter timeouts, and custom metrics.

Generation shares the configured run, dataset hashing, and saved report lifecycle. Its adapter, dataset labels, and score groups are defined in the [generation API](generation-api.md).

Performance runs share the artifact lifecycle and report raw request observations, workload settings, environment details, and measured summaries. See [performance workloads and timing boundaries](performance-api.md).

Robustness suites share the artifact lifecycle and report labeled behavioral checks with reproduction inputs and outputs. See the [robustness suite format](robustness-api.md).

Unified suites validate child configs before execution and store distinct evaluator results in one shared suite report. See [unified suites and CI](suite-and-ci.md).

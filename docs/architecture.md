# Architecture and retrieval contract

The first release evaluates retrieval quality in a local Python library and CLI. Users connect an existing retriever through an adapter. Generation, performance, and robustness evaluation are later milestones.

The CLI delegates to the library runner. The runner validates the configuration and dataset, calls the retriever adapter, and passes standardized rankings to the retrieval evaluator. The evaluator computes per-query scores and macro averages. Terminal and JSON reporters consume the run results. Run metadata identifies the dataset, configuration, and software versions.

Use the `src/ragbench/` package layout described in `plan.md`. Keep contracts in `core`, integrations in `adapters`, loaders in `datasets`, metric logic in `evaluators/retrieval`, orchestration in `evaluation`, and output in `reporting`. Keep tests under `tests/` and external adapter examples under `examples/`. Evaluators depend on core contracts and standardized rankings. Vendor-specific dependencies belong in optional adapters.

## Connecting a retriever

Implement `BaseRetriever` with the synchronous signature `retrieve(self, query: str, k: int) -> list[RetrievedDocument]`. Pass an instance to the Python runner or select its adapter class in the CLI configuration once those entry points are available. The runner supplies the dataset's query text and a positive integer `k`.

- Return zero to `k` results in best-to-worst order. Ranks are contiguous and start at 1.
- Use a unique, stable `doc_id` per result. The ID must match the exact ID used in the dataset.
- A `RetrievedDocument` has `doc_id`, a positive integer `rank`, an optional finite numeric `score`, and optional `metadata` with string keys. Document the score's meaning and direction if the adapter supplies it. Metrics use the returned order.
- An empty list is a valid ranking. If retrieval fails, raise an exception so the runner can associate it with the query. The runner rejects rankings that violate the contract and identifies the failing query.

For the dataset example, an adapter that finds `doc_101` first can return `[RetrievedDocument(doc_id="doc_101", rank=1)]` for any positive `k`.

## Retrieval scoring

Compute each metric for every configured positive `K`, using at most the first `K` results. Let `hits` be the number of returned IDs in that prefix with a positive ground-truth grade.

| Metric | Calculation per query |
| --- | --- |
| Recall@K | `hits / number of relevant IDs` |
| Precision@K | `hits / K`, including for short result lists |
| Hit Rate@K | `1` if `hits > 0`, otherwise `0` |
| MRR@K | `1 / rank of the first relevant result` within the prefix, or `0` if there is no hit |
| nDCG@K | `DCG@K / IDCG@K`. DCG sums `(2^grade - 1) / log2(rank + 1)` over returned results in the prefix. Unjudged IDs have grade zero. IDCG applies the same formula to ground-truth grades in descending order, truncated at K. |

Missing relevant documents contribute no hits. Score ties follow the returned order. Duplicate result IDs invalidate the ranking. A valid empty ranking scores zero on every metric. Each aggregate is the arithmetic mean of valid per-query scores for the same metric and cutoff. A run with no valid scores has no aggregate score for that metric. Report failed queries with diagnostics. Use hand-calculated cases to verify the formulas at the metrics checkpoint.

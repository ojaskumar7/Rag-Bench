# Unified suites and CI

```sh
ragbench suite --config configs/example-suite.yaml
ragbench report --run-id "$RUN_ID"
```

Set `RUN_ID` to the printed run ID. A suite manifest selects retrieval,
generation, performance, and robustness evaluations. Each entry points to an
ordinary evaluator config and must match its `evaluation.type`. Entry paths
are relative to the manifest. Dataset paths remain relative to the child config.
The suite validates the manifest and all evaluator configs before starting the
evaluators.

Suite output settings control storage and presentation. The suite keeps one
`<output-directory>/<run-id>/report.json` with the manifest hash, child configs,
dataset hashes, evaluator-specific results, and threshold decisions. Adding
`html` saves a static summary alongside the JSON. Child configs still work
independently with `ragbench run`.

## CI thresholds

A threshold path follows the keys of an evaluator's JSON result. It must
resolve to a finite numeric value. Examples include `aggregate.3.recall`,
`aggregate.deterministic.exact_match.mean`,
`summary.latency.retrieval.p95_ms`, and `summary.overall.failed`.

```yaml
experiment:
  name: retrieval-check
evaluators:
  retrieval:
    config: example-retrieval.yaml
    thresholds:
      aggregate.3.recall:
        min: 0.9
output:
  directory: ../results
  formats: [terminal, json]
```

Use inclusive `min` and `max` limits. For a regression gate, create a baseline
suite report in the same output directory and set the candidate manifest's
top-level `baseline_run_id`. Use `max_drop` for higher-is-better scores and
`max_increase` for quantities where an increase is worse. Both limits use
absolute differences in the metric's units.

Regression checks require matching dataset hashes and evaluator settings.
They also check retrieval's scored query IDs, generation's score coverage, or
the full benchmark environment where applicable. The adapter can differ so
that the candidate can evaluate a different system. A missing metric or an
incompatible baseline fails the gate and reports the reason.

Run the suite command directly from CI. Failed gates, failed robustness cases,
and evaluator errors produce a nonzero status. When artifact output is enabled,
the CLI saves the result before exiting. An evaluator error during execution
is recorded while other selected evaluators continue.

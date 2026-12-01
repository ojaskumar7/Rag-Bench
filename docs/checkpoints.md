# Implementation checkpoints

## Checkpoint 0 · Design baseline

Reviewed the scope, package layout, data models, retriever interface, and metric policies in the project plan. The [architecture](architecture.md) documents how to connect an adapter and how evaluators consume vendor-independent rankings. The [dataset format](dataset-format.md) gives complete valid and invalid examples.

The MVP requires positive integer grades, rejects duplicate retrieval results, and uses `K` as the precision denominator even for short lists. The architecture records per-query failure handling and how aggregate scores are calculated. These decisions establish the contracts that the package and metric tests will exercise in later checkpoints.

Verification is at the design level. Both JSON examples were parsed, and their expected validity was checked against the documented rules. The next checkpoint covers the Python package and core models.

## Checkpoint 1 · Core contracts

Created the installable `src/ragbench` package with Pydantic models, a public exception base, and the abstract `BaseRetriever` interface. Added a sample dataset and a deterministic adapter that imports the installed library and returns ranked document IDs. The README records how to install and run it.

The models enforce field types, reject unknown fields, and check uniqueness within datasets and queries. The package declares Python 3.11 or later and Pydantic as its sole runtime dependency. Package metadata reserves rights pending selection of a distribution license.

Verified an editable install from a clean Git clone on Python 3.12 using locally cached dependencies because PyPI was unreachable. The 15 tests passed, Ruff lint and formatting checks passed, and the example returned `doc_101` and `doc_205` in order. Checkpoint 2 covers the dataset loader and its diagnostics.

## Checkpoint 2 · Dataset loading and validation

Added `load_dataset` and the `ragbench dataset validate` command. Both validate the file through the existing Pydantic models. A `DatasetError` identifies the file and supplies read, syntax, or field diagnostics. Field errors within a query include its ID when available. The sample retriever now uses the same loader.

The CLI uses standard-library `argparse` for its first command. Validation runs independently of retrieval. All 26 tests and both Ruff checks passed. The installed command returned status `0` for the sample dataset and status `1` with field diagnostics for invalid data. Checkpoint 3 covers adapter execution.

## Checkpoint 3 · Adapter and retrieval execution

Added `run_retrieval()` to send each query and the requested `k` to a `BaseRetriever` and return validated rankings keyed by query ID. The custom adapter example converts ordered IDs from a search function into standardized records. The runner revalidates each document and checks ranking size, rank order, and ID uniqueness.

Chose to stop at the first failure. `RetrievalError` identifies the failing query and preserves the adapter exception as its cause. The complete suite passed with 39 tests, both Ruff checks passed, and the sample run printed `doc_101` followed by `doc_205` for `q001`. Checkpoint 4 covers retrieval metrics.

## Checkpoint 4 · Retrieval metrics

Implemented Recall, Precision, Hit Rate, MRR, and graded nDCG. The evaluator takes validated rankings and distinct positive cutoffs, then returns per-query scores and macro averages indexed by cutoff. The nDCG calculation scales actual and ideal gains by the same factor to keep large grades finite.

Verified all five metrics against hand-calculated values. Tests cover empty and short rankings, missed relevant IDs, tied native scores, graded and ideal rankings, and macro averages across multiple queries. All 54 tests and both Ruff checks passed. Checkpoint 5 covers CLI orchestration and reports.

## Checkpoint 5 · Retrieval CLI MVP

Added `ragbench run --config` and a sample YAML config. The command validates configuration before importing the adapter, runs retrieval and scoring, and renders the selected metrics. The JSON report includes per-query and aggregate scores, dataset identity, the config, run timestamps, and package version.

Relative dataset and output paths use the config file's directory. The sample adapter ships with the package so the installed CLI can import it directly. The JSON exporter replaces `report.json` atomically. Run history and comparison follow in Checkpoint 6.

All 61 tests and both Ruff checks passed. Integration tests cover an external adapter, invalid config before adapter import, and report output errors. A clean clone and fresh Python 3.12 environment ran the installed command using locally cached dependencies.

## Checkpoint 6 · Run persistence and comparison

Each completed run has a UUID and records the SHA-256 of the dataset bytes used. JSON reports live under `<output-directory>/<run-id>/report.json`, preserving existing reports. The file store uses JSON directories for this checkpoint. SQLite remains an option if file storage becomes limiting.

Added `report` to reopen a saved summary and `compare` to display baseline and candidate values, score deltas, and configuration or dataset differences. A drop greater than `--max-drop` causes exit status `1` when the dataset hashes match. With different dataset contents, comparison displays the deltas and skips regression checks.

Verified unique reports, reopening, threshold behavior, dataset changes, and invalid report handling. All 63 tests and both Ruff checks passed. The installed CLI saved, reopened, and compared two sample runs. Checkpoint 7 covers retrieval evaluator maturity.

## Checkpoint 7 · Retrieval v1

Added tag filters, macro-average tag slices, optional metadata export, and
per-evaluation custom metrics. Configured runs retain fail-fast behavior by
default. Continue mode records query failures and skips explicitly. Timed
retrieval delegates deadline enforcement to the adapter. Regression checks
require matching scored query IDs and metric definitions as well as dataset
contents.

Documented the stable top-level Python imports, configuration, and extension
contracts in [Retrieval v1 API](retrieval-api.md). The SQLite FTS5 example uses
a real full-text index and returns ranked sample documents. Batch retrieval
remains optional and was deferred.

Verified stable imports, report round trips, default and continue failure
policies, score slices, metadata, custom metrics, comparison behavior, and a
timed SQLite search. All 72 tests and both Ruff checks passed. The SQLite
example returned Recall@1 of 0.5 and Recall@3 of 1.0.

## Checkpoint 8 · Generation evaluation

Added labeled generation datasets, a standalone generator interface, and
deterministic exact-match, citation, and abstention checks. Optional judge
adapters score correctness, groundedness, and relevance. Reports keep those
assessments separate and retain the judge settings, explanations, and evidence.

The existing CLI runs and reopens generation reports using the shared file store.
The [generation guide](generation-api.md) describes the Python API, input format,
and judge extension. Verification used a fixture judge. The included generation
sample does not require a live provider.

The labeled example produced exact match of 0.5 across two queries, citation
validity of 0.75 across two answers, and abstention accuracy of 1.0 across
three queries. All 78 tests and both Ruff checks passed. Checkpoint 9 covers
performance evaluation.

## Checkpoint 9 · Performance evaluation

Added retrieval, generation, and composed pipeline workloads with separate
warm-up and measured phases, repeated dataset passes, and configurable steady
or burst concurrency. Reports retain each request observation and summarize
successful latency, total and successful throughput, errors, timeouts, and
available usage. Adapter calls use cooperative timeout enforcement.

The [performance guide](performance-api.md) documents timing boundaries,
workload settings, and environment metadata. Verified percentile interpolation,
actual worker overlap, ordered observations, timeout and error accounting,
usage totals, and CLI report persistence. All 83 tests and both Ruff checks
passed. Checkpoint 10 covers robustness evaluation.

## Checkpoint 10 · Robustness evaluation

Added a tagged suite format with explicit response, citation, and cross-case
expectations. Results record passes, mismatches, and adapter errors by case,
category, and tag. Saved artifacts include the fixtures, expected behaviors,
outputs, and diagnostics needed for reproduction. The CLI saves the result
before returning a failure status.

The [robustness guide](robustness-api.md) documents the suite format and adapter
contract. The source-boundary check uses harmless quoted text against the bundled
in-process fixture. Its result covers fixture behavior.

The packaged suite passed all 11 cases. Verification also covered a deliberate
mismatch, an adapter error, an invalid reference, preserved reproduction inputs,
and a saved failure report. All 88 tests and both Ruff checks passed.
Checkpoint 11 covers unified suites and release work.

## Checkpoint 11 · Unified suites and release preparation

Added a suite manifest for any selection of the four evaluators. Reports retain
each evaluator's result and configuration beneath a shared run ID. CI gates
support absolute thresholds and regressions against saved suites. HTML output
is optional. See [unified suites and CI](suite-and-ci.md).

Added test and build workflows, a manually triggered release workflow, version
1.0.0 artifacts, a changelog, and a [release runbook](release.md). The wheel and
source distribution both installed in fresh Python 3.12 environments using
cached dependencies, ran the sample suite, and reopened the saved report.
All 92 tests and both Ruff checks passed.

Both PyPI endpoints returned 404 for the proposed name. Name acceptance,
TestPyPI staging, and production publication still need index-side verification.
The release awaits the maintainer's license decision and Trusted Publisher setup.

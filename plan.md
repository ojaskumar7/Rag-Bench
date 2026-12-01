# RAGBench --- Project Plan

**Project type:** General-purpose RAG testing and evaluation framework\
**Primary language:** Python\
**Initial interface:** CLI\
**Integration model:** Adapter-based\
**Development approach:** Incremental, checkpoint-driven implementation\
**Initial focus:** Retrieval evaluation\
**Long-term scope:** Retrieval, generation, performance, and robustness
testing

------------------------------------------------------------------------

## 1. Vision and goals

RAGBench is a framework for testing, benchmarking, comparing, and
debugging Retrieval-Augmented Generation (RAG) systems.

It should let a developer connect an existing RAG system through a
small, documented adapter contract, run a reproducible test suite, and
inspect standardized results. The framework must not require users to
build their RAG pipeline with a particular framework, vector database,
embedding model, or LLM provider.

### Long-term capabilities

1.  **Retrieval evaluation** --- measure whether the right source
    documents are retrieved and ranked well.
2.  **Generation evaluation** --- measure whether generated answers are
    correct, grounded, relevant, and properly cited.
3.  **Performance evaluation** --- measure latency, throughput,
    concurrency behavior, token usage, and cost where available.
4.  **Robustness evaluation** --- test behavior under ambiguous,
    unanswerable, conflicting, noisy, adversarial, and otherwise
    difficult inputs.

These capabilities will be implemented one at a time. The architecture
should make room for all four from the beginning without forcing the
first milestone to implement them all.

### Product principles

-   **Framework-agnostic:** integrate through adapters, not
    framework-specific assumptions.
-   **Modular:** each evaluator owns its metrics and test logic.
-   **Reproducible:** record dataset identity, configuration, versions,
    and run metadata.
-   **Extensible:** allow custom adapters, metrics, evaluators, and
    report formats.
-   **Correct before comprehensive:** validate metric implementations
    with small hand-calculated examples.
-   **Core-first:** the Python library works independently of the CLI.
-   **No hidden judging:** distinguish deterministic metrics from
    model-based or heuristic judgments.

### Distribution model

-   **Primary distribution:** publish the Python package to PyPI so users
    can install it with `pip install <package-name>`.
-   **Source and collaboration:** host the source repository, issues,
    documentation, and contribution workflow on GitHub.
-   **Installation for contributors:** support editable installation
    from a local clone with `pip install -e .`.
-   **CLI and library:** expose a command-line entry point while keeping
    the Python API usable independently of the CLI.
-   **Optional future distribution:** consider Docker after the local
    Python package and CLI are stable; do not make Docker a requirement
    for the MVP.
-   **Name check:** verify that the intended package name is available
    on PyPI before publishing. Do not assume `ragbench` is available.

------------------------------------------------------------------------

## 2. Scope and non-goals

### Initial release (MVP)

The MVP is retrieval-only and should support:

-   A standard retriever adapter interface.
-   A versioned dataset format with query IDs and relevant document IDs.
-   Dataset loading and validation.
-   Retrieval execution at configurable `k` values.
-   Recall@K, Precision@K, Hit Rate@K, MRR, and nDCG@K.
-   Per-query and aggregate metrics.
-   JSON and readable terminal reports.
-   A CLI to validate datasets and run evaluations.
-   Unit and integration tests.
-   A small example retriever that does not require an external service.

### Later releases

  -----------------------------------------------------------------------
  Area                                Planned capabilities
  ----------------------------------- -----------------------------------
  Retrieval                           Additional ranking metrics, graded
                                      relevance, filters, metadata-aware
                                      evaluation, custom metrics

  Generation                          Answer correctness,
                                      faithfulness/groundedness, answer
                                      relevance, citation correctness,
                                      abstention quality

  Performance                         End-to-end and stage latency,
                                      p50/p95/p99, throughput,
                                      concurrency, timeouts, errors,
                                      token usage and cost

  Robustness                          Unanswerable and ambiguous queries,
                                      conflicting/outdated sources, noisy
                                      retrieval, paraphrases, adversarial
                                      and prompt-injection test cases

  Developer experience                More adapters, plugin discovery,
                                      richer reports, experiment
                                      comparison, optional dashboard
  -----------------------------------------------------------------------

### Explicit non-goals

RAGBench is not intended to:

-   Build or host the user's RAG pipeline.
-   Replace a vector database or search engine.
-   Require LangChain, LlamaIndex, Haystack, or any one ecosystem.
-   Treat LLM-as-a-judge output as objective ground truth.
-   Automatically claim that a system is production-ready based on a
    single score.

------------------------------------------------------------------------

## 3. Architecture

### Conceptual flow

``` text
                 CLI / Python API
                        |
                 Experiment Runner
                        |
          +-------------+-------------+
          |             |             |
      Dataset       Evaluator      Run Config
       Loader       Selection       & Metadata
          |             |
          |      +------+-------------------------+
          |      |              |                 |
          |  Retrieval       Generation        Performance
          |  Evaluator       Evaluator         Evaluator
          |      |              |                 |
          |      +--------------+-----------------+
          |                     |
          |                Robustness
          |                Evaluator
          |                     |
          +------> Adapter / System Under Test
                                |
                       Standardized Outputs
                                |
                       Results & Artifacts
                                |
                   Terminal / JSON / Reports
```

The diagram shows the eventual architecture. In the MVP, only the
retrieval evaluator is implemented. The other evaluator slots are
architectural boundaries, not empty implementations that need to be
built immediately.

### Main components

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  CLI                                 Parse user commands and
                                      configuration; call library
                                      services

  Experiment runner                   Coordinate a run, validate inputs,
                                      call the system adapter and
                                      evaluators

  Dataset layer                       Load, validate, identify, and
                                      describe evaluation datasets

  Adapter layer                       Convert a user's retriever into
                                      RAGBench's standard contract

  Evaluators                          Evaluate one quality or operational
                                      dimension

  Metrics                             Small, independently testable
                                      calculations

  Result models                       Standardize per-query, aggregate,
                                      and run-level outputs

  Reporting                           Render results to terminal and
                                      export machine-readable artifacts

  Storage                             Persist run metadata and results;
                                      initially files, later optional
                                      SQLite
  -----------------------------------------------------------------------

### Dependency direction

Keep dependencies pointing inward:

-   CLI calls application services / runner.
-   Runner depends on core contracts and evaluator interfaces.
-   Evaluators depend on core models and metric interfaces.
-   Adapters implement core contracts.
-   Reporting consumes result models.
-   Core models must not import CLI, reporting, or vendor-specific
    integrations.

This prevents a CLI or a specific integration from becoming the center
of the framework.

------------------------------------------------------------------------

## 4. Repository structure

Start with the following structure. Add modules only when their first
checkpoint is reached; planned directories do not need to be populated
in the MVP.

``` text
ragbench/
├── pyproject.toml
├── README.md
├── PLAN.md
├── LICENSE
├── .gitignore
├── configs/
│   └── example-retrieval.yaml
├── datasets/
│   └── sample-retrieval.json
├── examples/
│   ├── basic_retriever.py
│   └── custom_adapter.py
├── src/
│   └── ragbench/
│       ├── __init__.py
│       ├── cli.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── interfaces.py
│       │   ├── config.py
│       │   └── exceptions.py
│       ├── adapters/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   └── registry.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   └── validator.py
│       ├── evaluators/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   └── retrieval/
│       │       ├── __init__.py
│       │       ├── evaluator.py
│       │       └── metrics/
│       │           ├── __init__.py
│       │           ├── recall.py
│       │           ├── precision.py
│       │           ├── hit_rate.py
│       │           ├── mrr.py
│       │           └── ndcg.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── runner.py
│       │   └── result.py
│       ├── reporting/
│       │   ├── __init__.py
│       │   ├── terminal.py
│       │   └── json_report.py
│       ├── storage/
│       │   ├── __init__.py
│       │   └── file_store.py
│       └── utils/
│           ├── __init__.py
│           └── logging.py
├── tests/
│   ├── unit/
│   │   ├── test_dataset_validation.py
│   │   ├── test_recall.py
│   │   ├── test_precision.py
│   │   ├── test_hit_rate.py
│   │   ├── test_mrr.py
│   │   └── test_ndcg.py
│   ├── integration/
│   │   ├── test_retrieval_evaluation.py
│   │   └── test_cli.py
│   └── fixtures/
│       ├── datasets/
│       │   └── tiny_dataset.json
│       └── expected_results.json
└── docs/
    ├── architecture.md
    ├── dataset-format.md
    └── adapter-guide.md
```

When generation evaluation is started, add `evaluators/generation/`. Do
the same for `performance/` and `robustness/`. Do not create a generic
`metrics/` directory that mixes unrelated metric types; keep metrics
beside the evaluator that owns their semantics.

------------------------------------------------------------------------

## 5. Core contracts and data model decisions

Finalize these contracts before implementing a large number of features.

### 5.1 RetrievedDocument

Represents one item returned by a retriever.

Proposed fields:

-   `doc_id: str` --- stable identifier used to match ground truth.
-   `score: float | None` --- optional native retrieval score.
-   `rank: int` --- one-based position in the returned ranking.
-   `metadata: dict[str, Any]` --- optional metadata, if useful and safe
    to retain.

The framework should not require a score because some retrievers return
ranked results without meaningful comparable scores. Rank and stable
document identity are essential.

### 5.2 QuerySample

Represents one evaluation query.

Proposed fields:

-   `query_id: str`
-   `query: str`
-   `relevant_documents: list[RelevantDocument]`
-   Optional tags or metadata for slicing results.

`RelevantDocument` contains:

-   `doc_id: str`
-   `relevance: int` or a documented non-negative relevance grade.

Use relevance grades for nDCG. For binary metrics, treat grades greater
than zero as relevant.

### 5.3 Dataset

Represents a named collection of query samples.

Proposed fields:

-   `dataset_name`
-   `version`
-   `queries`
-   Optional description and metadata.

Validation should check unique query IDs, non-empty queries, valid
relevance grades, and duplicate relevant document IDs within a query.
Define the policy for queries with no relevant documents; for the MVP,
reject them by default with a clear validation error rather than
silently scoring them.

### 5.4 BaseRetriever

The initial synchronous contract can be:

``` python
class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        ...
```

Document these rules:

-   Return no more than `k` results unless the contract explicitly
    changes.
-   Return results in best-to-worst order.
-   Use one-based ranks, with no duplicate document IDs in a single
    result list.
-   Use stable document IDs that match the dataset's relevance labels.
-   Scores may be absent; if present, their direction and interpretation
    should be documented by the adapter.
-   Do not assume scores from different retrievers are comparable.

A later version can add batch retrieval, async retrieval, filters,
namespaces, and lifecycle hooks without making them MVP requirements.

### 5.5 EvaluationResult

Keep result types explicit:

-   Per-query metric values.
-   Aggregate metric values.
-   Run metadata.
-   Errors and skipped-query information, if any.

Record the aggregation method and metric parameters, including each `k`.
Do not store only a single final score.

------------------------------------------------------------------------

## 6. Dataset format

Use JSON for the first version. Example:

``` json
{
  "dataset_name": "sample-retrieval",
  "version": "1.0",
  "queries": [
    {
      "query_id": "q001",
      "query": "What is retrieval augmented generation?",
      "relevant_documents": [
        {"doc_id": "doc_101", "relevance": 2},
        {"doc_id": "doc_205", "relevance": 1}
      ]
    }
  ]
}
```

Dataset rules:

-   Document IDs must be stable and unique within a query's relevance
    list.
-   Relevance must be a non-negative integer; zero means not relevant if
    explicitly represented, while positive values indicate graded
    relevance.
-   For the initial format, it is simplest to list only relevant
    documents and require relevance greater than zero.
-   A query with no known relevant documents is invalid for ordinary
    retrieval metric aggregation unless a later explicit
    unanswerable-query evaluation mode is selected.
-   Dataset files should be versioned or hashed in run metadata so
    results can be traced to their exact inputs.

Do not require the source document text in the evaluation dataset. The
retriever is evaluated on document identity and ranking; text storage
can remain with the system under test.

------------------------------------------------------------------------

## 7. Evaluation metrics and policies

### Retrieval metrics

  -----------------------------------------------------------------------
  Metric                  Meaning                 Input requirement
  ----------------------- ----------------------- -----------------------
  Recall@K                Fraction of known       Relevant ID set
                          relevant documents
                          found in top K

  Precision@K             Fraction of top K       Relevant ID set
                          results that are
                          relevant

  Hit Rate@K              Whether at least one    Relevant ID set
                          relevant result appears
                          in top K

  MRR@K                   Reciprocal rank of the  Relevant ID set
                          first relevant result

  nDCG@K                  Ranking quality using   Relevance grades
                          graded relevance
  -----------------------------------------------------------------------

Evaluate at configurable K values, for example `[1, 3, 5, 10, 20]`.

Policies to document and test:

-   **Short result lists:** Precision@K normally uses K as the
    denominator, even if fewer than K results are returned. This
    penalizes retrievers that return too few results. Make the policy
    explicit.
-   **Duplicate results:** reject or normalize duplicates at the adapter
    boundary; never count the same document twice.
-   **Missing relevant documents:** count as not retrieved.
-   **Ties:** metrics based on returned order use the adapter's returned
    order. Do not invent a tie-breaking rule based on scores.
-   **Aggregation:** report macro averages across valid queries, plus
    per-query scores.
-   **Empty ground truth:** reject by default in retrieval evaluation.
-   **nDCG:** use a documented gain function, such as `2^relevance - 1`,
    and a documented logarithmic discount.

Use hand-calculated fixtures to verify every metric. Metric correctness
is a release blocker.

------------------------------------------------------------------------

## 8. Configuration and CLI

### Example configuration

``` yaml
experiment:
  name: deterministic-baseline
  description: Retrieval scores for the packaged sample adapter
dataset:
  path: ../datasets/sample-retrieval.json
retriever:
  adapter: custom
  module: ragbench.adapters.example
  class: ExampleRetriever
evaluation:
  type: retrieval
  k_values: [1, 3, 5]
  metrics: [recall, precision, hit_rate, mrr, ndcg]
output:
  directory: ../results
  formats: [terminal, json]
```

The config should be validated with typed models. Avoid arbitrary code
execution from untrusted configuration files. Importing a user-specified
adapter module executes Python code, so treat adapter configuration as
trusted local code and document that clearly.

### Initial CLI commands

``` bash
ragbench dataset validate datasets/sample-retrieval.json

ragbench run --config configs/example-retrieval.yaml

ragbench report --run-id <run_id>

ragbench compare <run_id_1> <run_id_2>
```

Implement commands incrementally. `dataset validate` and `run` are MVP
commands. Add report and compare after run persistence exists.

------------------------------------------------------------------------

## 9. Phased implementation roadmap

The plan is organized into roughly 20-hour learning/building blocks.
Time estimates are planning estimates, not deadlines. A checkpoint is
complete only when its acceptance criteria pass.

### Phase 0 --- Project definition and design (5--8 hours)

**Goal:** remove ambiguity before implementation.

Tasks:

-   [x] Confirm product scope and non-goals.
-   [x] Finalize repository structure.
-   [x] Finalize `RetrievedDocument`, `RelevantDocument`, `QuerySample`,
    and `Dataset`.
-   [x] Finalize `BaseRetriever` contract.
-   [x] Decide metric edge-case policies.
-   [x] Write short architecture and dataset-format documents.

**Checkpoint 0 --- Design baseline**

-   [x] A developer can understand how to connect a retriever from the
    adapter contract.
-   [x] Dataset format is documented with a valid and invalid example.
-   [x] Metric definitions and edge-case policies are documented.
-   [x] No evaluator depends on a vendor-specific retriever.

**Exit condition:** contracts are stable enough to implement. Small
changes are expected, but avoid building on unresolved semantics.

### Phase 1 --- Package foundation and data contracts (20 hours)

**Goal:** create a valid Python package and reliable core models.

Tasks:

-   [x] Initialize `pyproject.toml` and `src/` package layout.
-   [x] Add package metadata: name, version, description, Python
    compatibility, dependencies, and license metadata.
-   [x] Configure package discovery for the `src/` layout.
-   [x] Configure formatting, linting, and pytest.
-   [x] Implement core data models with Pydantic.
-   [x] Implement core exceptions.
-   [x] Implement the abstract retriever contract.
-   [x] Create a tiny sample dataset.
-   [x] Add tests for model validation and serialization.
-   [x] Add a minimal README with installation and project purpose.

**Checkpoint 1 --- Core contracts work**

-   [x] Package installs in editable mode from a fresh clone.
-   [x] Package metadata and dependency declarations are valid.
-   [x] Models validate correct inputs.
-   [x] Invalid IDs, ranks, relevance grades, and malformed records fail
    clearly.
-   [x] Adapter contract is importable without optional integrations.
-   [x] Unit tests pass.

**Exit condition:** core contracts can be imported and used by a
separate example project.

### Phase 2 --- Dataset loading and validation (20 hours)

**Goal:** reliably load evaluation datasets.

Tasks:

-   [x] Implement JSON dataset loader.
-   [x] Implement schema and semantic validation.
-   [x] Check unique query IDs.
-   [x] Check duplicate relevant document IDs.
-   [x] Validate query text and relevance grades.
-   [x] Define and enforce empty-ground-truth policy.
-   [x] Add useful validation errors with query IDs and field paths.
-   [x] Add `ragbench dataset validate`.

**Checkpoint 2 --- Dataset validation works**

-   [x] Valid sample dataset loads into typed models.
-   [x] Invalid fixtures produce actionable errors.
-   [x] Dataset validation does not invoke a retriever.
-   [x] CLI exits with a non-zero status for invalid data.
-   [x] Tests cover valid, malformed, and edge-case datasets.

**Exit condition:** dataset problems are caught before an evaluation run
starts.

### Phase 3 --- Adapter and retrieval execution (20 hours)

**Goal:** execute a dataset against a retriever through the standard
contract.

Tasks:

-   [x] Implement a simple in-memory or deterministic sample retriever.
-   [x] Implement a custom adapter example.
-   [x] Normalize adapter outputs to `RetrievedDocument`.
-   [x] Validate rank order, result count, and duplicate IDs.
-   [x] Implement per-query retrieval execution.
-   [x] Define adapter error handling and run failure behavior.
-   [x] Add integration tests using a fake retriever.

**Checkpoint 3 --- Framework-agnostic execution works**

-   [x] A user can implement `BaseRetriever` without modifying RAGBench.
-   [x] Runner sends each query and requested K to the adapter.
-   [x] Returned results are normalized and validated.
-   [x] Adapter failures identify the failing query and preserve useful
    diagnostics.
-   [x] A complete dataset can be executed with a fake retriever.

**Exit condition:** RAGBench can collect ranked document IDs for every
query.

### Phase 4 --- Retrieval metrics (20 hours)

**Goal:** implement correct and independently testable retrieval
metrics.

Tasks:

-   [x] Implement Recall@K.
-   [x] Implement Precision@K.
-   [x] Implement Hit Rate@K.
-   [x] Implement MRR@K.
-   [x] Implement nDCG@K with graded relevance.
-   [x] Support configurable K values.
-   [x] Produce per-query metric values.
-   [x] Produce macro aggregate values.
-   [x] Test empty results, short results, missing relevant IDs, and
    ranking edge cases.

**Checkpoint 4 --- Metric correctness**

-   [x] Every metric has unit tests with hand-calculated expected
    values.
-   [x] nDCG tests include graded relevance and ideal ranking.
-   [x] Metrics are independent of the adapter implementation.
-   [x] Metric outputs include their K parameter.
-   [x] Aggregate scores can be traced back to per-query scores.

**Exit condition:** metric results are trusted for the documented
policies.

### Phase 5 --- Evaluation runner and reports (20 hours)

**Goal:** produce a complete end-to-end retrieval evaluation.

Tasks:

-   [x] Implement the evaluation orchestration layer.
-   [x] Add the `ragbench` console-script entry point in
    `pyproject.toml`.
-   [x] Validate that the installed `ragbench` command works in a clean
    environment.
-   [x] Validate config before starting.
-   [x] Load dataset and adapter.
-   [x] Execute retrieval and calculate metrics.
-   [x] Build a run-level result model.
-   [x] Render a readable terminal summary.
-   [x] Export JSON results.
-   [x] Include per-query results and run metadata.
-   [x] Add an end-to-end integration test.

**Checkpoint 5 --- First usable MVP**

-   [x] One command runs a retrieval evaluation from a config file.
-   [x] Terminal output shows aggregate metrics.
-   [x] JSON output contains per-query and aggregate metrics.
-   [x] Failures are reported clearly.
-   [x] A fresh environment can install and run the example.
-   [x] All unit and integration tests pass.

**Exit condition:** an external developer can evaluate a custom
retriever without editing RAGBench internals.

### Phase 6 --- Run persistence and experiment comparison (20 hours)

**Goal:** compare retrieval systems and configuration changes over time.

Tasks:

-   [x] Assign unique run IDs.
-   [x] Save run artifacts to a predictable directory.
-   [x] Record dataset hash, config, package version, timestamps, and
    adapter identity.
-   [x] Implement `ragbench report`.
-   [x] Implement `ragbench compare`.
-   [x] Compare metric values across runs.
-   [x] Flag regressions using user-configurable thresholds.
-   [x] Consider SQLite only if file-based storage becomes limiting.

**Checkpoint 6 --- Reproducible experiments**

-   [x] A run can be reopened by ID.
-   [x] Two runs can be compared on the same dataset.
-   [x] Dataset or configuration differences are visible.
-   [x] Regressions are identified without hiding the underlying values.
-   [x] Results are not overwritten accidentally.

**Exit condition:** RAGBench supports repeatable
baseline-versus-candidate retrieval experiments.

### Phase 7 --- Retrieval evaluator maturity (20 hours)

**Goal:** make retrieval testing more useful for real systems.

Tasks:

-   [x] Add query-level filtering and result slicing by tags.
-   [x] Support optional metadata in query and retrieved-document
    records.
-   [x] Add custom metric registration.
-   Deferred optional batch retrieval. The synchronous contract covers
    the retrieval v1 use cases.
-   [x] Define timeout and partial-failure behavior.
-   [x] Add one real integration example, selected by implementation
    convenience.
-   [x] Document adapter development and metric extension.
-   [x] Define and document the stable public Python API that users and
    custom adapters are expected to import.
-   [x] Add compatibility tests for the documented public imports.

**Checkpoint 7 --- Retrieval v1**

-   [x] Custom adapters are documented and tested.
-   [x] Custom metrics can be added without editing the runner.
-   [x] Evaluation slices can be inspected.
-   [x] Failures and skipped queries are represented explicitly.
-   [x] Public APIs and configuration are documented.

**Exit condition:** retrieval evaluation is a stable, independently
useful release.

------------------------------------------------------------------------

## 10. Expansion roadmap: all four testing dimensions

Do not start these phases until the retrieval v1 checkpoint is complete.
Each evaluator should use the same experiment lifecycle and result
conventions, but own its own inputs, metrics, and semantics.

### Phase 8 --- Generation evaluation (future, approximately 20--40 hours)

**Purpose:** evaluate answers produced by a RAG system.

First define a generation-capable adapter or a separate optional
generation interface. It should return a standardized answer record
containing the answer text, retrieved context references, citations, and
optional usage metadata.

Planned tests and metrics:

-   [x] Answer correctness against reference answers.
-   [x] Faithfulness / groundedness against supplied context.
-   [x] Answer relevance to the query.
-   [x] Citation presence and citation-to-source validity.
-   [x] Abstention behavior for unanswerable questions.
-   [x] Deterministic checks where possible.
-   [x] Optional LLM-as-a-judge evaluator with judge model, prompt, and
    version recorded.
-   [x] Per-example explanations and evidence for judge-based scores.

**Checkpoint 8 --- Generation evaluation works**

-   [x] Generation tests can run without changing retrieval-only users'
    adapters.
-   [x] Deterministic and model-judged scores are clearly distinguished.
-   [x] Judge configuration and outputs are recorded.
-   [x] Results include per-example values and aggregate summaries.
-   [x] A small labeled generation dataset has verified expected
    behavior.

### Phase 9 --- Performance evaluation (future, approximately 20--40 hours)

**Purpose:** measure system speed, capacity, and operational behavior.

Planned measurements:

-   [x] Retrieval latency.
-   [x] Generation latency and end-to-end latency where supported.
-   [x] p50, p95, and p99 latency.
-   [x] Throughput and requests per second.
-   [x] Concurrent request behavior.
-   [x] Timeout and error rates.
-   [x] Token usage and estimated cost when the adapter exposes them.
-   [x] Warm-up runs and repeated measurements.
-   [x] Load profiles and configurable concurrency.

**Checkpoint 9 --- Performance tests are reproducible**

-   [x] Measurement boundaries are documented.
-   [x] Warm-up and measured iterations are separated.
-   [x] Percentiles are calculated from raw observations.
-   [x] Concurrency settings and environment metadata are recorded.
-   [x] Performance reports distinguish errors, timeouts, and successful
    requests.

Performance comparisons should record hardware, network, model, and
service configuration where available. Avoid presenting results from
different environments as directly comparable without qualification.

### Phase 10 --- Robustness evaluation (future, approximately 20--40 hours)

**Purpose:** test behavior on difficult, degraded, or adversarial
inputs.

Planned test categories:

-   [x] Ambiguous queries.
-   [x] Unanswerable queries.
-   [x] Paraphrased and reformulated queries.
-   [x] Conflicting source documents.
-   [x] Outdated or superseded documents.
-   [x] Noisy, duplicated, or irrelevant documents.
-   [x] Long and multi-part queries.
-   [x] Retrieval failures and empty result sets.
-   [x] Source-boundary behavior with harmless quoted instructions in a local
    retrieval fixture.
-   [x] Perturbation tests with expected invariants or acceptable
    behavior.

**Checkpoint 10 --- Robustness suites work**

-   [x] Test cases are categorized and tagged.
-   [x] Expected behavior is explicit for each test.
-   [x] Robustness outcomes are reported separately from ordinary
    relevance metrics.
-   [x] Failures include enough input and result context to reproduce
    them.
-   [x] The source-boundary check runs against an in-process synthetic fixture.

### Phase 11 --- Unified test suites and developer experience (future, approximately 20--40 hours)

**Purpose:** make the framework cohesive and convenient to use.

Tasks:

-   [x] Allow a run to select multiple evaluator types.
-   [x] Provide shared run metadata and artifact organization.
-   [x] Add evaluator-specific configuration validation.
-   [x] Add suite-level pass/fail thresholds.
-   [x] Add regression checks for CI.
-   [x] Add optional HTML report.
-   Additional integrations are deferred pending user demand.
-   [x] Document installation, adapters, datasets, metrics, and CI
    usage.
-   [x] Add GitHub Actions for automated tests and package build checks.
-   [x] Build both wheel and source distributions.
-   [x] Test installation from the built distributions in a clean
    environment.
-   [ ] Verify the chosen package name is available on PyPI; resolve
    naming conflicts before release.
-   [ ] Configure and test a release on TestPyPI.
-   [ ] Publish the first stable package release to PyPI.
-   [x] Document upgrade, version compatibility, and release procedures.
-   [x] Use semantic versioning and maintain release notes.
-   [x] Considered Docker distribution and deferred it until a concrete deployment or
    reproducibility need arises.

**Checkpoint 11 --- Unified RAG test harness**

-   [x] One configuration can run selected retrieval, generation,
    performance, and robustness suites.
-   [x] Evaluator outputs remain separately interpretable.
-   [x] CI can fail on configured regressions or thresholds.
-   [x] Reports link results to exact datasets and configurations.
-   [x] Core use remains possible without installing optional
    integrations.
-   [ ] A user can install the released package from PyPI and run the
    documented CLI workflow.
-   [x] Wheel and source distributions install successfully.
-   [x] Release checks and publishing steps are documented and repeatable.

Local implementation and package checks are complete. Index publication remains pending.

------------------------------------------------------------------------

## 11. Testing strategy for RAGBench itself

RAGBench is a testing tool, so its own correctness needs special
attention.

### Unit tests

Test small components independently:

-   Data-model validation.
-   Dataset validation.
-   Each metric.
-   Result aggregation.
-   Configuration parsing.
-   Report serialization.

### Integration tests

Test complete flows:

-   Dataset → adapter → retrieval results → metrics → report.
-   CLI command → evaluation run → saved artifacts.
-   Invalid adapter output → useful failure report.

### Contract tests

Create reusable tests that every adapter must pass:

-   Returns the expected type.
-   Respects requested K.
-   Preserves ranking order.
-   Uses unique, stable document IDs.
-   Handles empty results.
-   Surfaces errors predictably.

### Golden tests

Keep tiny datasets with hand-calculated expected metrics. These catch
regressions when the metric or aggregation code changes.

### Performance tests of the harness

Later, measure RAGBench's own overhead separately from the system under
test. Do not accidentally include dataset loading or report rendering in
retriever latency.

------------------------------------------------------------------------

## 12. Technical choices

Use a small dependency set initially.

  -----------------------------------------------------------------------
  Need                    Suggested choice        Reason
  ----------------------- ----------------------- -----------------------
  Language                Python                  Ecosystem and
                                                  user-defined adapters

  Models and validation   Pydantic                Typed contracts and
                                                  validation

  CLI                     Typer                   Clear command structure

  CLI rendering           Rich                    Readable tables and
                                                  progress

  Testing                 pytest                  Unit, integration, and
                                                  contract tests

  Config                  YAML + Pydantic         Readable configuration
                                                  with validation

  Packaging               `pyproject.toml`        Standard Python
                                                  packaging

  Distribution            PyPI + GitHub            pip installation;
                                                  source, issues, and
                                                  collaboration

  Build tooling            Python build tools       Produce wheel and
                                                  source distributions

  CI                      GitHub Actions            Automated tests and
                                                  package build checks

  Initial artifacts       JSON files              Simple and inspectable

  Later run database      SQLite                  Local experiment
                                                  history

  Optional load testing   Locust or a small       Concurrent performance
                          custom async runner     tests
  -----------------------------------------------------------------------

Avoid adding FastAPI, Streamlit, a database server, or a task queue to
the MVP. The core should remain a local Python library and CLI.

------------------------------------------------------------------------

## 13. Definition of done

A phase is not complete just because the code runs once.

Every checkpoint should satisfy:

1.  **Functionality:** the described behavior works.
2.  **Correctness:** unit tests cover normal and edge cases.
3.  **Integration:** the component works with neighboring modules.
4.  **Usability:** errors and outputs are understandable.
5.  **Documentation:** public behavior and configuration are documented.
6.  **Reproducibility:** inputs and relevant configuration can be
    identified.
7.  **No unnecessary coupling:** new code does not break the
    architecture's dependency boundaries.

Before moving to the next phase, run the complete test suite and update
the README or relevant documentation.

For a public release, additionally verify clean-environment installation,
wheel and source distributions, package metadata, CLI entry points, and
the documented TestPyPI/PyPI publishing procedure.

------------------------------------------------------------------------

## 14. First implementation session

Start with only these tasks:

1.  Create the repository and `src/ragbench` package.
2.  Add `pyproject.toml` with initial package metadata, pytest, and
    basic formatting/linting configuration.
3.  Implement `RetrievedDocument`, `RelevantDocument`, `QuerySample`,
    and `Dataset`.
4.  Implement `BaseRetriever`.
5.  Create one tiny dataset and one deterministic fake retriever.
6.  Write tests for the models and adapter contract.

Do not implement all metrics, CLI commands, database storage, or future
evaluators in the first session.

**First concrete milestone:** a separately written retriever can
implement the RAGBench contract, accept a query, and return validated
standardized document results.

------------------------------------------------------------------------

## 15. Risks and decisions to revisit

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Adapter contract becomes too        Keep the MVP minimal; add optional
  restrictive                         capabilities through explicit
                                      interfaces

  Metrics are implemented             Document formulas and edge cases;
  inconsistently                      use hand-calculated golden tests

  LLM judge scores are treated as     Record judge model, prompt, and
  ground truth                        uncertainty; separate judge metrics
                                      from deterministic metrics

  Performance results are misleading  Record environment and measurement
                                      boundaries

  Framework becomes too large too     Complete and stabilize one
  early                               evaluator at a time

  Vendor-specific dependencies leak   Keep integrations optional and
  into core                           behind adapters

  Results cannot be reproduced        Save dataset hash, config,
                                      versions, and run metadata
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 16. Final milestone map

  Checkpoint   Deliverable                            Status
  ------------ -------------------------------------- ---------
  0            Architecture and contracts finalized   Complete
  1            Python package and core models         Complete
  2            Dataset loader and validation          Complete
  3            Adapter and retrieval execution        Complete
  4            Retrieval metrics verified             Complete
  5            Retrieval-only CLI MVP                 Complete
  6            Run persistence and comparison         Complete
  7            Retrieval v1                           Complete
  8            Generation evaluator                   Complete
  9            Performance evaluator                  Complete
  10           Robustness evaluator                   Complete
  11           Unified RAG framework and PyPI release Publication pending

**Guiding rule:** Build a reliable retrieval testing tool first, but
preserve the contracts and experiment lifecycle needed to grow it into a
complete, general-purpose RAG testing harness.

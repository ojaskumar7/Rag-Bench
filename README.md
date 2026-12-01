# RAGBench

RAGBench is a Python toolkit for evaluating retrieval-augmented generation
systems through retriever adapters. Run a retrieval evaluation from YAML to
get per-query and aggregate scores. Run the [generation example](docs/generation-api.md)
to evaluate answers, citations, and abstention.

## Run a retrieval evaluation

From the repository root, install the package and run the sample config.

```sh
python -m pip install -e .
ragbench run --config configs/example-retrieval.yaml
```

The sample command prints a run ID and macro-average table. With `json` enabled,
it writes per-query scores, aggregate scores, and run metadata to
`results/<run-id>/report.json`. Each run has its own report. Reports from before
Checkpoint 6 remain at `results/report.json`.

Use the IDs printed by two runs to reopen and compare their reports.

```sh
ragbench report --run-id <run-id>
ragbench compare <baseline-id> <candidate-id> --max-drop 0.02
```

Both commands look in `results` under the current directory by default. Use
`--runs-dir` when the reports are stored elsewhere. Comparison shows baseline
and candidate scores, signed deltas, and configuration differences. A reported
regression is a drop greater than `--max-drop` for matching dataset contents,
scored query IDs, and metric definitions. A regression causes exit status `1`.
The threshold defaults to `0`. The comparison still shows shared score deltas
when inputs differ.

Relative dataset and output paths are resolved from the config file's directory.
To evaluate your retriever, set `retriever.module` and `retriever.class` to an
importable `BaseRetriever` subclass that can be constructed without arguments.
Install the module in the same environment or put it on `PYTHONPATH`. Use trusted
configs because importing the configured adapter executes its Python code.

## Run the full suite

```sh
ragbench suite --config configs/example-suite.yaml
```

The suite runs all four sample evaluators, saves their results under one run ID,
and exits with a nonzero status if a configured gate fails. See the
[unified suite guide](docs/suite-and-ci.md) for thresholds and CI usage.

## Install and try the contracts

With Python 3.11 or later, run from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/basic_retriever.py
```

The example loads the sample JSON dataset and uses `run_retrieval()` to run
every query through a deterministic retriever. It prints the ranked document IDs
for each query. See [the custom adapter example](examples/custom_adapter.py) for
wrapping an existing search function.

To score the sample at cutoffs 1 and 3 from Python:

```python
from examples.basic_retriever import SAMPLE_DATASET, ExampleRetriever
from ragbench.datasets import load_dataset
from ragbench.evaluation import run_retrieval
from ragbench.evaluators.retrieval import evaluate_retrieval

dataset = load_dataset(SAMPLE_DATASET)
cutoffs = [1, 3]
rankings = run_retrieval(dataset, ExampleRetriever(), k=max(cutoffs))
scores = evaluate_retrieval(dataset, rankings, cutoffs)
print(scores.aggregate[3]["recall"])
```

To check a dataset file on its own, run:

```sh
ragbench dataset validate datasets/sample-retrieval.json
```

The command prints a summary for a valid file. Dataset failures exit with status
`1` and print diagnostics to standard error.

Run the project's tests with `uv run pytest`. Run lint and format checks with
`uv run ruff check` and `uv run ruff format --check`.

- [Retriever contract and scoring policies](docs/architecture.md)
- [Dataset format](docs/dataset-format.md)
- [Retrieval v1 API, configuration, and extensions](docs/retrieval-api.md)
- [Generation API, datasets, and optional judges](docs/generation-api.md)
- [Performance workloads and timing boundaries](docs/performance-api.md)
- [Robustness suites and adapter contract](docs/robustness-api.md)
- [Build, install, and release procedure](docs/release.md)
- [Implementation checkpoints](docs/checkpoints.md)

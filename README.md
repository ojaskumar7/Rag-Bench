# RAGBench

RAGBench is a Python toolkit for evaluating retrieval-augmented generation
systems through retriever adapters. Its first milestone provides the core
dataset and retriever contracts.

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
- [Implementation checkpoints](docs/checkpoints.md)

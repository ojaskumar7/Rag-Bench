"""Command-line entry point for RAGBench."""

import argparse
import sys
from pathlib import Path

from ragbench.core.exceptions import RAGBenchError
from ragbench.datasets import load_dataset
from ragbench.evaluation.experiment import run_experiment
from ragbench.reporting.json_report import write_json_report
from ragbench.reporting.terminal import render_terminal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench")
    commands = parser.add_subparsers(required=True)
    dataset = commands.add_parser("dataset", help="Work with evaluation datasets")
    dataset_commands = dataset.add_subparsers(required=True)
    validate = dataset_commands.add_parser("validate", help="Validate a JSON dataset")
    validate.add_argument("path", type=Path, help="Path to the JSON dataset")
    validate.set_defaults(handler=_validate_dataset)
    run = commands.add_parser("run", help="Run a configured retrieval evaluation")
    run.add_argument(
        "--config", type=Path, required=True, help="Path to the YAML config"
    )
    run.set_defaults(handler=_run)
    args = parser.parse_args(argv)

    try:
        args.handler(args)
    except RAGBenchError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _validate_dataset(args: argparse.Namespace) -> None:
    result = load_dataset(args.path)
    print(f"Valid dataset {result.dataset_name!r} (version {result.version}).")


def _run(args: argparse.Namespace) -> None:
    result = run_experiment(args.config)
    output = result.metadata.config.output
    report_path = None
    if "json" in output.formats:
        directory = result.metadata.config_path.parent / output.directory
        report_path = write_json_report(result, directory)
    if "terminal" in output.formats:
        print(render_terminal(result))
    if report_path is not None:
        print(f"JSON report written to {report_path}")


if __name__ == "__main__":
    raise SystemExit(main())

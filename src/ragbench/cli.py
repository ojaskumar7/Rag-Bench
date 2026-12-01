"""Command-line entry point for RAGBench."""

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ragbench.core.exceptions import RAGBenchError
from ragbench.datasets import load_dataset
from ragbench.evaluation.experiment import run_experiment
from ragbench.reporting.comparison import render_comparison
from ragbench.reporting.terminal import render_terminal
from ragbench.storage.file_store import DEFAULT_RUNS_DIR, load_run, save_run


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
    report = commands.add_parser("report", help="Reopen a saved evaluation")
    report.add_argument(
        "--run-id", required=True, help="ID printed when saving the run"
    )
    report.set_defaults(handler=_report)
    compare = commands.add_parser("compare", help="Compare two saved evaluations")
    compare.add_argument("baseline_id")
    compare.add_argument("candidate_id")
    compare.add_argument("--max-drop", type=_max_drop, default=Decimal(0))
    compare.set_defaults(handler=_compare)
    for command in (report, compare):
        command.add_argument(
            "--runs-dir",
            type=Path,
            default=DEFAULT_RUNS_DIR,
            help="Directory containing saved runs (default: results)",
        )
    args = parser.parse_args(argv)

    try:
        return args.handler(args) or 0
    except RAGBenchError as error:
        print(error, file=sys.stderr)
        return 1


def _validate_dataset(args: argparse.Namespace) -> None:
    result = load_dataset(args.path)
    print(f"Valid dataset {result.dataset_name!r} (version {result.version}).")


def _run(args: argparse.Namespace) -> int:
    result = run_experiment(args.config)
    output = result.metadata.config.output
    report_path = None
    if "json" in output.formats:
        directory = result.metadata.config_path.parent / output.directory
        report_path = save_run(result, directory)
    print(f"Run ID: {result.metadata.run_id}")
    if "terminal" in output.formats:
        print(render_terminal(result))
    if report_path is not None:
        print(f"JSON report written to {report_path}")
    if result.failures and not result.per_query:
        print("No queries scored because retrieval failed.", file=sys.stderr)
        return 1
    return 0


def _report(args: argparse.Namespace) -> None:
    print(render_terminal(load_run(args.run_id, args.runs_dir)))


def _compare(args: argparse.Namespace) -> int:
    baseline = load_run(args.baseline_id, args.runs_dir)
    candidate = load_run(args.candidate_id, args.runs_dir)
    comparison, regressed = render_comparison(baseline, candidate, args.max_drop)
    print(comparison)
    return int(regressed)


def _max_drop(value: str) -> Decimal:
    try:
        threshold = Decimal(value)
        if threshold.is_finite() and 0 <= threshold <= 1:
            return threshold
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("max drop must be a number from 0 to 1")


if __name__ == "__main__":
    raise SystemExit(main())

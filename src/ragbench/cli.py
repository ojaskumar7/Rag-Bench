"""Command-line entry point for RAGBench."""

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ragbench.core.exceptions import RAGBenchError, ReportError
from ragbench.datasets import load_dataset
from ragbench.evaluation.configured import run_configured_experiment
from ragbench.evaluation.result import RunResult
from ragbench.generation import load_generation_dataset
from ragbench.reporting.comparison import render_comparison
from ragbench.reporting.render import render_evaluator
from ragbench.reporting.suite import render_suite, render_suite_html
from ragbench.robustness import load_robustness_suite
from ragbench.robustness.experiment import RobustnessRunResult
from ragbench.storage.file_store import DEFAULT_RUNS_DIR, SavedRun, load_run, save_run
from ragbench.suite.models import SuiteRunResult
from ragbench.suite.runner import run_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench")
    commands = parser.add_subparsers(required=True)
    dataset = commands.add_parser("dataset", help="Work with evaluation datasets")
    dataset_commands = dataset.add_subparsers(required=True)
    validate = dataset_commands.add_parser("validate", help="Validate a JSON dataset")
    validate.add_argument("path", type=Path, help="Path to the JSON dataset")
    validate.add_argument(
        "--type", choices=("retrieval", "generation", "robustness"), default="retrieval"
    )
    validate.set_defaults(handler=_validate_dataset)
    run = commands.add_parser("run", help="Run a configured evaluation")
    run.add_argument(
        "--config", type=Path, required=True, help="Path to the YAML config"
    )
    run.set_defaults(handler=_run)
    suite = commands.add_parser("suite", help="Run a suite with CI thresholds")
    suite.add_argument(
        "--config", type=Path, required=True, help="Path to the suite YAML"
    )
    suite.set_defaults(handler=_run_suite)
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
    loaders = {
        "retrieval": load_dataset,
        "generation": load_generation_dataset,
        "robustness": load_robustness_suite,
    }
    result = loaders[args.type](args.path)
    print(f"Valid dataset {result.dataset_name!r} (version {result.version}).")


def _run(args: argparse.Namespace) -> int:
    result = run_configured_experiment(args.config)
    _publish(result)
    if isinstance(result, RobustnessRunResult):
        counts = result.summary.overall
        if counts.failed or counts.errors:
            print(
                "Robustness suite contains failed checks or adapter errors.",
                file=sys.stderr,
            )
            return 1
    if isinstance(result, RunResult) and result.failures and not result.per_query:
        print("No queries scored because retrieval failed.", file=sys.stderr)
        return 1
    return 0


def _run_suite(args: argparse.Namespace) -> int:
    result = run_suite(args.config)
    _publish(result)
    if not result.passed:
        print(
            "Suite failed. See evaluator details and threshold results.",
            file=sys.stderr,
        )
    return int(not result.passed)


def _publish(result: SavedRun) -> None:
    output = result.metadata.config.output
    report_path = None
    html = (
        render_suite_html(result)
        if isinstance(result, SuiteRunResult) and "html" in output.formats
        else None
    )
    if "json" in output.formats or html is not None:
        directory = result.metadata.config_path.parent / output.directory
        report_path = save_run(result, directory, html=html)
    print(f"Run ID: {result.metadata.run_id}")
    if "terminal" in output.formats:
        _print_report(result)
    if report_path is not None:
        print(f"JSON report written to {report_path}")
    if report_path is not None and html is not None:
        print(f"HTML report written to {report_path.with_suffix('.html')}")


def _report(args: argparse.Namespace) -> None:
    _print_report(load_run(args.run_id, args.runs_dir))


def _print_report(result: SavedRun) -> None:
    print(
        render_suite(result)
        if isinstance(result, SuiteRunResult)
        else render_evaluator(result)
    )


def _compare(args: argparse.Namespace) -> int:
    baseline = load_run(args.baseline_id, args.runs_dir)
    candidate = load_run(args.candidate_id, args.runs_dir)
    if not isinstance(baseline, RunResult) or not isinstance(candidate, RunResult):
        raise ReportError("compare requires two retrieval runs")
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

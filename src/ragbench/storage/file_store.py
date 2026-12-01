"""Store completed runs in separate directories."""

from contextlib import suppress
from pathlib import Path
from uuid import UUID

from pydantic import TypeAdapter, ValidationError

from ragbench.core.exceptions import ReportError
from ragbench.evaluation.configured import EvaluatorRun
from ragbench.evaluation.result import RunResult
from ragbench.reporting.json_report import write_json_report, write_report
from ragbench.suite.models import SuiteRunResult

DEFAULT_RUNS_DIR = Path("results")
SavedRun = EvaluatorRun | SuiteRunResult
_saved_run = TypeAdapter(SavedRun)


def save_run(result: SavedRun, directory: Path, *, html: str | None = None) -> Path:
    run_directory = directory / str(result.metadata.run_id)
    try:
        run_directory.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise ReportError(
            f"could not write report in {str(run_directory)!r}: {error}"
        ) from error

    html_path = run_directory / "report.html"
    try:
        if html is not None:
            write_report(html_path, html)
        return write_json_report(result, run_directory)
    except ReportError:
        with suppress(OSError):
            html_path.unlink(missing_ok=True)
            run_directory.rmdir()
        raise


def load_run(run_id: str, directory: Path) -> SavedRun:
    try:
        identifier = UUID(run_id)
        if identifier.version != 4 or str(identifier) != run_id:
            raise ValueError("expected a canonical version 4 UUID")
    except ValueError as error:
        raise ReportError(f"invalid run ID {run_id!r}: {error}") from error

    path = directory / str(identifier) / "report.json"
    try:
        result = _saved_run.validate_json(path.read_bytes())
    except OSError as error:
        raise ReportError(
            f"could not read run report {str(path)!r}: {error}"
        ) from error
    except ValidationError as error:
        raise ReportError(
            f"invalid run report {str(path)!r}: {error.error_count()} validation errors"
        ) from error

    if result.metadata.run_id != identifier:
        raise ReportError(f"run ID in {str(path)!r} does not match its directory")

    if not isinstance(result, RunResult):
        return result

    evaluation = result.metadata.config.evaluation
    expected_metrics = set(evaluation.metrics)
    expected_cutoffs = set(evaluation.k_values) if result.per_query else set()
    for aggregate in (
        result.aggregate,
        *(slice_.aggregate for slice_ in result.slices.values()),
    ):
        if aggregate.keys() != expected_cutoffs or any(
            scores.keys() != expected_metrics for scores in aggregate.values()
        ):
            raise ReportError(
                f"aggregate scores in {str(path)!r} do not match its config"
            )
    return result

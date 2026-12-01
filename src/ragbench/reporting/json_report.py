"""Write the evaluation result to a JSON file."""

from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from ragbench.core.exceptions import ReportError
from ragbench.evaluation.result import RunResult


def write_json_report(result: RunResult, directory: Path) -> Path:
    """Atomically replace report.json after the entire report has been written."""
    path = directory / "report.json"
    temporary_path = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(result.model_dump_json(indent=2, by_alias=True) + "\n")
        temporary_path.replace(path)
    except OSError as error:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)
        raise ReportError(f"could not write report {str(path)!r}: {error}") from error
    return path

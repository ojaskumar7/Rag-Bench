"""Write the evaluation result to a JSON file."""

from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel

from ragbench.core.exceptions import ReportError


def write_json_report(result: BaseModel, directory: Path) -> Path:
    """Atomically replace report.json after the entire report has been written."""
    path = directory / "report.json"
    try:
        content = result.model_dump_json(indent=2, by_alias=True) + "\n"
    except ValueError as error:
        raise ReportError(
            f"could not serialize report {str(path)!r}: {error}"
        ) from error
    return write_report(path, content)


def write_report(path: Path, content: str) -> Path:
    directory = path.parent
    temporary_path = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        temporary_path.replace(path)
    except (OSError, UnicodeError) as error:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)
        raise ReportError(f"could not write report {str(path)!r}: {error}") from error
    return path

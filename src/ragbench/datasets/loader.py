"""Load a local UTF-8 JSON dataset."""

import json
from hashlib import sha256
from pathlib import Path
from typing import NoReturn, TypeVar

from pydantic import BaseModel, ValidationError

from ragbench.core.exceptions import DatasetError
from ragbench.core.models import Dataset

DatasetModel = TypeVar("DatasetModel", bound=BaseModel)


def load_dataset(path: str | Path) -> Dataset:
    """Return a validated dataset or raise DatasetError with file diagnostics."""
    dataset, _ = load_dataset_with_hash(path)
    return dataset


def load_dataset_with_hash(path: str | Path) -> tuple[Dataset, str]:
    """Return the dataset and the SHA-256 digest of the exact bytes used."""
    return load_typed_dataset(path, Dataset)


def load_typed_dataset(
    path: str | Path, model: type[DatasetModel]
) -> tuple[DatasetModel, str]:
    path = Path(path)
    try:
        content = path.read_bytes()
        text = content.decode("utf-8")
    except OSError as error:
        raise DatasetError(
            f"{str(path)!r}: could not read dataset: {error.strerror}"
        ) from error
    except UnicodeDecodeError as error:
        raise DatasetError(
            f"{str(path)!r}: invalid UTF-8 at byte {error.start + 1}"
        ) from error

    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise DatasetError(
            f"{str(path)!r}: invalid JSON at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    except (ValueError, RecursionError) as error:
        raise DatasetError(f"{str(path)!r}: invalid JSON: {error}") from error

    try:
        dataset = model.model_validate(data)
    except ValidationError as error:
        details = "\n".join(
            _format_issue(issue["loc"], issue["msg"], data)
            for issue in error.errors(include_url=False, include_input=False)
        )
        raise DatasetError(f"{str(path)!r}: invalid dataset\n{details}") from error

    return dataset, sha256(content).hexdigest()


def _reject_constant(constant: str) -> NoReturn:
    raise ValueError(f"{constant} is not a JSON number")


def _format_issue(location: tuple[str | int, ...], message: str, data: object) -> str:
    field = ""
    for part in location:
        if isinstance(part, int):
            field += f"[{part}]"
        else:
            field += f".{part}" if field else part

    context = ""
    if (
        len(location) >= 2
        and location[0] == "queries"
        and isinstance(location[1], int)
        and isinstance(data, dict)
        and isinstance(queries := data.get("queries"), list)
    ):
        record = queries[location[1]]
        if isinstance(record, dict):
            query_id = record.get("query_id")
            if isinstance(query_id, str) and query_id.strip():
                context = f" (query_id={query_id!r})"

    return f"  {field or 'dataset'}{context}: {message}"

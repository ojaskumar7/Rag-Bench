"""Command-line entry point for RAGBench."""

import argparse
import sys
from pathlib import Path

from ragbench.core.exceptions import DatasetError
from ragbench.datasets import load_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragbench")
    commands = parser.add_subparsers(required=True)
    dataset = commands.add_parser("dataset", help="Work with evaluation datasets")
    dataset_commands = dataset.add_subparsers(required=True)
    validate = dataset_commands.add_parser("validate", help="Validate a JSON dataset")
    validate.add_argument("path", type=Path, help="Path to the JSON dataset")
    args = parser.parse_args(argv)

    try:
        result = load_dataset(args.path)
    except DatasetError as error:
        print(error, file=sys.stderr)
        return 1

    print(f"Valid dataset {result.dataset_name!r} (version {result.version}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

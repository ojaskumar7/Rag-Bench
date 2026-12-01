"""Load labeled JSON datasets for answer evaluation."""

from pathlib import Path

from ragbench.datasets.loader import load_typed_dataset
from ragbench.generation.models import GenerationDataset


def load_generation_dataset(path: str | Path) -> GenerationDataset:
    dataset, _ = load_typed_dataset(path, GenerationDataset)
    return dataset

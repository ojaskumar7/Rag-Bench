"""Load a labeled robustness suite from JSON."""

from pathlib import Path

from ragbench.datasets.loader import load_typed_dataset
from ragbench.robustness.models import RobustnessSuite


def load_robustness_suite(path: str | Path) -> RobustnessSuite:
    suite, _ = load_typed_dataset(path, RobustnessSuite)
    return suite

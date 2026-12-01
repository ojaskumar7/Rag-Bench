import subprocess
import sys

from examples.basic_retriever import SAMPLE_DATASET


def test_validate_dataset_command_succeeds():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ragbench.cli",
            "dataset",
            "validate",
            str(SAMPLE_DATASET),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Valid dataset 'sample-retrieval'" in result.stdout
    assert not result.stderr


def test_validate_dataset_command_fails_on_invalid_input(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text("{}", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "ragbench.cli", "dataset", "validate", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert not result.stdout
    assert str(path) in result.stderr
    assert "queries: Field required" in result.stderr

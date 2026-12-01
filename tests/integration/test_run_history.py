import hashlib
import json
import os
import subprocess
import sys

import yaml

from examples.basic_retriever import SAMPLE_DATASET


def _cli(workspace, *args):
    return subprocess.run(
        [sys.executable, "-m", "ragbench.cli", *args],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": str(workspace)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_saved_runs_can_be_reopened_and_compared(tmp_path):
    dataset = tmp_path / "dataset.json"
    dataset.write_bytes(SAMPLE_DATASET.read_bytes())
    config = {
        "experiment": {"name": "baseline"},
        "dataset": {"path": "dataset.json"},
        "retriever": {
            "adapter": "custom",
            "module": "ragbench.adapters.example",
            "class": "ExampleRetriever",
        },
        "evaluation": {"type": "retrieval", "k_values": [3], "metrics": ["recall"]},
        "output": {"directory": "results", "formats": ["json"]},
    }
    config_file = tmp_path / "run.yaml"

    def run_and_read():
        config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
        process = _cli(tmp_path, "run", "--config", str(config_file))
        assert process.returncode == 0, process.stderr
        run_id = process.stdout.splitlines()[0].removeprefix("Run ID: ")
        path = tmp_path / "results" / run_id / "report.json"
        return run_id, json.loads(path.read_text(encoding="utf-8"))

    baseline, initial = run_and_read()
    repeated, _ = run_and_read()
    assert repeated != baseline
    assert initial["metadata"]["run_id"] == baseline
    assert (
        initial["metadata"]["dataset_sha256"]
        == hashlib.sha256(dataset.read_bytes()).hexdigest()
    )

    (tmp_path / "empty_adapter.py").write_text(
        "from ragbench.core.interfaces import BaseRetriever\n"
        "class Empty(BaseRetriever):\n"
        "    def retrieve(self, query, k):\n"
        "        return []\n",
        encoding="utf-8",
    )
    config["experiment"]["name"] = "candidate"
    config["retriever"].update(module="empty_adapter", **{"class": "Empty"})
    candidate, _ = run_and_read()
    baseline_path = tmp_path / "results" / baseline / "report.json"
    assert json.loads(baseline_path.read_text(encoding="utf-8")) == initial

    reopened = _cli(tmp_path, "report", "--run-id", baseline)
    assert reopened.returncode == 0, reopened.stderr
    assert "baseline" in reopened.stdout
    assert "1.0000" in reopened.stdout

    compared = _cli(tmp_path, "compare", baseline, candidate, "--max-drop", "0.25")
    assert compared.returncode == 1, compared.stderr
    assert "regression" in compared.stdout
    assert "1.0000" in compared.stdout and "0.0000" in compared.stdout
    assert "retriever" in compared.stdout
    assert (
        _cli(tmp_path, "compare", baseline, candidate, "--max-drop", "1").returncode
        == 0
    )

    dataset.write_bytes(dataset.read_bytes() + b"\n")
    changed, _ = run_and_read()
    mismatch = _cli(tmp_path, "compare", baseline, changed)
    assert mismatch.returncode == 0
    assert "Dataset SHA-256 differs" in mismatch.stdout
    assert "Regression checks skipped" in mismatch.stdout

    initial["aggregate"]["3"] = {}
    baseline_path.write_text(json.dumps(initial), encoding="utf-8")
    invalid = _cli(tmp_path, "report", "--run-id", baseline)
    assert invalid.returncode == 1
    assert "aggregate scores" in invalid.stderr


def test_invalid_run_id_is_reported(tmp_path):
    process = _cli(tmp_path, "report", "--run-id", "../another-directory")
    assert process.returncode == 1
    assert "invalid run ID" in process.stderr

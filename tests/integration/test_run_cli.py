import json
import os
import subprocess
import sys

import pytest
import yaml

from examples.basic_retriever import SAMPLE_DATASET
from ragbench.core.config import RunConfig

SAMPLE_CONFIG = SAMPLE_DATASET.parent.parent / "configs" / "example-retrieval.yaml"


@pytest.fixture
def config(tmp_path):
    contents = yaml.safe_load(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    contents["dataset"]["path"] = str(SAMPLE_DATASET)
    contents["output"]["directory"] = "results"
    return contents


def _run(config, tmp_path):
    config_directory = tmp_path / "config"
    config_directory.mkdir()
    config_path = config_directory / "retrieval.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "ragbench.cli", "run", "--config", str(config_path)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_run_external_adapter_writes_terminal_and_json(config, tmp_path):
    (tmp_path / "external_adapter.py").write_text(
        "from ragbench.core.interfaces import BaseRetriever\n"
        "from ragbench.core.models import RetrievedDocument\n"
        "class CustomRetriever(BaseRetriever):\n"
        "    def retrieve(self, query, k):\n"
        "        assert k == 5 and query.endswith('?')\n"
        "        return [RetrievedDocument(doc_id='doc_205', rank=1)]\n",
        encoding="utf-8",
    )
    config["retriever"].update(
        module="external_adapter", **{"class": "CustomRetriever"}
    )
    config["evaluation"]["metrics"] = ["recall", "precision"]
    (tmp_path / "sample.json").write_bytes(SAMPLE_DATASET.read_bytes())
    config["dataset"]["path"] = "../sample.json"

    process = _run(config, tmp_path)

    assert process.returncode == 0, process.stderr
    assert "Macro average" in process.stdout
    assert "precision" in process.stdout
    assert "ndcg" not in process.stdout
    assert not process.stderr
    run_id = process.stdout.splitlines()[0].removeprefix("Run ID: ")
    report_path = tmp_path / "config" / "results" / run_id / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["aggregate"]["1"] == {"recall": 0.5, "precision": 1.0}
    assert report["aggregate"]["5"] == {"recall": 0.5, "precision": 0.2}
    assert report["per_query"]["q001"] == report["aggregate"]
    assert report["metadata"]["config"] == RunConfig.model_validate(config).model_dump(
        by_alias=True
    )
    assert report["metadata"]["dataset_version"] == "1.0"
    assert report["metadata"]["aggregation"] == "macro"


@pytest.mark.parametrize(
    ("field", "value", "diagnostic"),
    [
        ("k_values", [1, 1], "evaluation.k_values must be unique"),
        ("k_values", [False], "evaluation.k_values.0"),
        ("metrics", ["unknown"], "evaluation.metrics.0"),
    ],
)
def test_invalid_config_is_rejected_before_import(
    config, tmp_path, field, value, diagnostic
):
    (tmp_path / "external_adapter.py").write_text(
        "from pathlib import Path\nPath('imported').touch()\n", encoding="utf-8"
    )
    config["retriever"]["module"] = "external_adapter"
    config["evaluation"][field] = value

    process = _run(config, tmp_path)

    assert process.returncode == 1
    assert diagnostic in process.stderr
    assert not (tmp_path / "imported").exists()
    assert not (tmp_path / "config" / "results").exists()


def test_adapter_import_failure_has_actionable_message(config, tmp_path):
    config["retriever"]["module"] = "absent_adapter_module"

    process = _run(config, tmp_path)

    assert process.returncode == 1
    assert (
        "could not initialize adapter 'absent_adapter_module.ExampleRetriever'"
        in process.stderr
    )
    assert "Traceback" not in process.stderr


def test_run_terminal_only_does_not_write_report(config, tmp_path):
    config["output"]["formats"] = ["terminal"]

    process = _run(config, tmp_path)

    assert process.returncode == 0, process.stderr
    assert "Macro average" in process.stdout
    assert not (tmp_path / "config" / "results").exists()


def test_run_reports_a_json_write_failure(config, tmp_path):
    output_file = tmp_path / "occupied"
    output_file.touch()
    config["output"]["directory"] = str(output_file)

    process = _run(config, tmp_path)

    assert process.returncode == 1
    assert "could not write report" in process.stderr
    assert "Traceback" not in process.stderr
    assert output_file.is_file()

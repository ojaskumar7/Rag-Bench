import json
from pathlib import Path

import yaml

from ragbench.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _suite(tmp_path, **overrides):
    data = {
        "experiment": {"name": "unified"},
        "output": {"directory": "runs", "formats": ["terminal", "json", "html"]},
        "evaluators": {
            kind: {"config": str(ROOT / f"configs/example-{kind}.yaml")}
            for kind in ("retrieval", "generation", "performance", "robustness")
        },
    }
    data.update(overrides)
    file = tmp_path / "suite.yaml"
    file.write_text(yaml.safe_dump(data), encoding="utf-8")
    return file, data


def _artifact(tmp_path, output):
    run_id = output.out.splitlines()[0].removeprefix("Run ID: ")
    directory = tmp_path / "runs" / run_id
    return (
        run_id,
        json.loads((directory / "report.json").read_text(encoding="utf-8")),
        directory,
    )


def test_unified_suite_saves_child_reports_and_html(tmp_path, capsys):
    suite, config = _suite(tmp_path)
    config["experiment"]["name"] = "<fixture>"
    config["evaluators"]["retrieval"]["thresholds"] = {
        "aggregate.3.recall": {"min": 0.9}
    }
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["suite", "--config", str(suite)]) == 0

    run_id, report, directory = _artifact(tmp_path, capsys.readouterr())
    assert report["passed"]
    assert set(report["evaluators"]) == set(config["evaluators"])
    for child in report["evaluators"].values():
        assert child["result"]["metadata"]["dataset_sha256"]
        assert child["result"]["metadata"]["config"]
    assert report["evaluators"]["retrieval"]["checks"][0]["value"] == 1
    html = (directory / "report.html").read_text(encoding="utf-8")
    assert "&lt;fixture&gt;" in html and "<fixture>" not in html
    assert (
        main(["report", "--run-id", run_id, "--runs-dir", str(directory.parent)]) == 0
    )
    assert "Unified suite" in capsys.readouterr().out


def test_suite_regression_gate_and_missing_metrics_fail_ci(tmp_path, capsys):
    suite, config = _suite(tmp_path)
    config["evaluators"] = {"generation": config["evaluators"]["generation"]}
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["suite", "--config", str(suite)]) == 0
    baseline, _, _ = _artifact(tmp_path, capsys.readouterr())

    config["baseline_run_id"] = baseline
    generation_config = yaml.safe_load(
        (ROOT / "configs/example-generation.yaml").read_text()
    )
    generation_config["dataset"]["path"] = str(ROOT / "datasets/sample-generation.json")
    generation_config["generator"] = {
        "module": "ragbench.adapters.generation_example",
        "class": "ExampleGenerator",
    }
    path = tmp_path / "generation.yaml"
    path.write_text(yaml.safe_dump(generation_config), encoding="utf-8")
    config["evaluators"]["generation"] = {
        "config": path.name,
        "thresholds": {
            "aggregate.deterministic.exact_match.mean": {"max_drop": 0},
            "aggregate.judged.correctness.mean": {"min": 0.5},
        },
    }
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["suite", "--config", str(suite)]) == 1

    _, report, _ = _artifact(tmp_path, capsys.readouterr())
    checks = {
        item["path"]: item for item in report["evaluators"]["generation"]["checks"]
    }
    assert checks["aggregate.deterministic.exact_match.mean"]["passed"]
    assert checks["aggregate.deterministic.exact_match.mean"]["baseline"] == 0.5
    assert not checks["aggregate.judged.correctness.mean"]["passed"]
    assert "unavailable" in checks["aggregate.judged.correctness.mean"]["detail"]


def test_suite_detects_a_real_regression_with_a_changed_adapter(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(tmp_path))
    suite, config = _suite(tmp_path)
    config["evaluators"] = {"retrieval": config["evaluators"]["retrieval"]}
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["suite", "--config", str(suite)]) == 0
    baseline, _, _ = _artifact(tmp_path, capsys.readouterr())

    (tmp_path / "suite_empty_adapter.py").write_text(
        "from ragbench import BaseRetriever\n"
        "class EmptyRetriever(BaseRetriever):\n"
        "    def retrieve(self, query, k):\n"
        "        return []\n",
        encoding="utf-8",
    )
    retrieval = yaml.safe_load((ROOT / "configs/example-retrieval.yaml").read_text())
    retrieval["dataset"]["path"] = str(ROOT / "datasets/sample-retrieval.json")
    retrieval["retriever"].update(
        module="suite_empty_adapter", **{"class": "EmptyRetriever"}
    )
    path = tmp_path / "retrieval.yaml"
    path.write_text(yaml.safe_dump(retrieval), encoding="utf-8")

    config["baseline_run_id"] = baseline
    config["evaluators"]["retrieval"] = {
        "config": path.name,
        "thresholds": {"aggregate.3.recall": {"max_drop": 0.1}},
    }
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["suite", "--config", str(suite)]) == 1
    _, report, _ = _artifact(tmp_path, capsys.readouterr())
    assert report["evaluators"]["retrieval"]["checks"][0] == {
        "path": "aggregate.3.recall",
        "passed": False,
        "detail": "drop exceeds 0.1",
        "value": 0,
        "baseline": 1,
    }


def test_wrong_child_type_is_rejected(tmp_path, capsys):
    suite, config = _suite(tmp_path)
    config["evaluators"]["retrieval"] = config["evaluators"]["generation"]
    suite.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["suite", "--config", str(suite)]) == 1
    assert "expected evaluation.type 'retrieval'" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()

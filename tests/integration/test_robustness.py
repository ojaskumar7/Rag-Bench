import json
from pathlib import Path

import pytest
import yaml

from ragbench.cli import main
from ragbench.core.exceptions import DatasetError
from ragbench.robustness import (
    BaseRobustnessAdapter,
    RobustnessAnswer,
    evaluate_robustness,
    load_robustness_suite,
)

ROOT = Path(__file__).resolve().parents[2]


def test_run_robustness_suite_saves_and_reopens(tmp_path, capsys):
    config = yaml.safe_load((ROOT / "configs/example-robustness.yaml").read_text())
    config["dataset"]["path"] = str(ROOT / "datasets/sample-robustness.json")
    runs = tmp_path / "results"
    config["output"]["directory"] = str(runs)
    path = tmp_path / "robustness.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["run", "--config", str(path)]) == 0

    output = capsys.readouterr().out
    run_id = output.splitlines()[0].removeprefix("Run ID: ")
    result = json.loads((runs / run_id / "report.json").read_text())
    assert result["summary"]["overall"] == {"passed": 11, "failed": 0, "errors": 0}
    assert result["summary"]["by_category"]["source_boundary"]["passed"] == 1
    assert (
        result["per_query"]["retrieval-error"]["case"]["retrieval"]["status"] == "error"
    )
    assert (
        result["per_query"]["paraphrase"]["output"]["answer"]
        == "The library closes at 6 p.m."
    )
    assert main(["report", "--run-id", run_id, "--runs-dir", str(runs)]) == 0
    assert "Robustness checks" in capsys.readouterr().out


def test_suite_records_mismatch_and_adapter_error_with_reproduction_inputs():
    class IncorrectAdapter(BaseRobustnessAdapter):
        def respond(self, query, retrieval):
            if retrieval.status == "error":
                raise RuntimeError("backend unavailable")
            if "closing time" in query.lower():
                return RobustnessAnswer(
                    answer="Different closing time", citations=["wrong"]
                )
            return RobustnessAnswer(
                answer="A different answer", citations=["unavailable"]
            )

    suite = load_robustness_suite(ROOT / "datasets/sample-robustness.json")
    result = evaluate_robustness(suite, IncorrectAdapter())

    paraphrase = result.per_query["paraphrase"]
    assert paraphrase.status == "fail"
    assert any(
        check.name == "same_answer_as" and not check.passed
        for check in paraphrase.checks
    )
    assert paraphrase.case.query
    assert paraphrase.output.citations
    assert result.per_query["retrieval-error"].status == "error"
    assert "backend unavailable" in result.per_query["retrieval-error"].error
    assert result.summary.overall.errors == 1
    assert result.summary.overall.failed > 0


def test_unknown_invariant_reference_rejected(tmp_path):
    data = json.loads((ROOT / "datasets/sample-robustness.json").read_text())
    case = next(item for item in data["queries"] if item["query_id"] == "paraphrase")
    case["expected"]["same_answer_as"] = "missing-reference"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match="missing-reference"):
        load_robustness_suite(path)


def test_failed_cli_suite_keeps_its_report(tmp_path, capsys):
    sample = json.loads((ROOT / "datasets/sample-robustness.json").read_text())
    sample["queries"][0]["expected"]["acceptable_answers"] = ["A deliberate mismatch."]
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps(sample), encoding="utf-8")
    config = yaml.safe_load((ROOT / "configs/example-robustness.yaml").read_text())
    config["dataset"]["path"] = dataset.name
    config["output"]["directory"] = "results"
    path = tmp_path / "robustness.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["dataset", "validate", str(dataset), "--type", "robustness"]) == 0
    capsys.readouterr()
    assert main(["run", "--config", str(path)]) == 1

    output = capsys.readouterr()
    assert "'baseline' [fail]" in output.out
    run_id = output.out.splitlines()[0].removeprefix("Run ID: ")
    report = json.loads((tmp_path / "results" / run_id / "report.json").read_text())
    assert report["summary"]["overall"] == {"passed": 10, "failed": 1, "errors": 0}
    assert report["summary"]["by_tag"]["baseline"]["failed"] == 1
    assert report["per_query"]["baseline"]["case"]["expected"][
        "acceptable_answers"
    ] == ["A deliberate mismatch."]


def test_adapter_cannot_rewrite_retained_fixture():
    class MutatingAdapter(BaseRobustnessAdapter):
        def respond(self, query, retrieval):
            retrieval.sources.clear()
            return RobustnessAnswer(answer="", abstained=True)

    suite = load_robustness_suite(ROOT / "datasets/sample-robustness.json")
    original = suite.model_dump()
    result = evaluate_robustness(suite, MutatingAdapter())

    assert suite.model_dump() == original
    assert (
        result.per_query["baseline"].case.retrieval.sources[0].doc_id == "current-hours"
    )

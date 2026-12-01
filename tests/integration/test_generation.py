import json
from pathlib import Path

import pytest
import yaml

from ragbench.cli import main
from ragbench.core.exceptions import DatasetError, GenerationError
from ragbench.generation import (
    Answer,
    BaseGenerationJudge,
    BaseGenerator,
    ContextSource,
    JudgeAssessment,
    Judgment,
    evaluate_generation,
    load_generation_dataset,
)

ROOT = Path(__file__).resolve().parents[2]


def test_sample_generation_run_saves_and_reopens(tmp_path, capsys):
    config = yaml.safe_load((ROOT / "configs/example-generation.yaml").read_text())
    config["dataset"]["path"] = str(ROOT / "datasets/sample-generation.json")
    config["output"]["directory"] = str(tmp_path / "results")
    config_path = tmp_path / "generation.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["run", "--config", str(config_path)]) == 0
    output = capsys.readouterr().out
    run_id = output.splitlines()[0].removeprefix("Run ID: ")
    report_path = tmp_path / "results" / run_id / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["aggregate"]["deterministic"]["exact_match"] == {
        "mean": 0.5,
        "count": 2,
    }
    assert report["aggregate"]["deterministic"]["citation_validity"] == {
        "mean": 0.75,
        "count": 2,
    }
    assert report["aggregate"]["deterministic"]["abstention_accuracy"] == {
        "mean": 1.0,
        "count": 3,
    }
    assert report["aggregate"]["judged"] == {}
    assert "exact_match" not in report["per_query"]["g003"]["deterministic"]
    assert (
        main(["report", "--run-id", run_id, "--runs-dir", str(report_path.parents[1])])
        == 0
    )
    assert "Deterministic checks" in capsys.readouterr().out


def test_judge_scores_and_evidence_are_reported_separately():
    from ragbench.generation import JudgeSettings

    class Generator(BaseGenerator):
        def generate(self, query):
            return Answer(
                answer="The answer",
                context=[ContextSource(doc_id="d1", text="support")],
            )

    class Judge(BaseGenerationJudge):
        def judge(self, sample, output, settings):
            assert settings.prompt == "Score against the supplied sources."
            assert output.context[0].text == "support"
            grade = Judgment(score=0.5, explanation="Partial support", evidence=["d1"])
            return JudgeAssessment(
                correctness=grade, groundedness=grade, relevance=grade
            )

    settings = JudgeSettings(
        model="fixture", prompt="Score against the supplied sources.", version="1"
    )
    dataset = load_generation_dataset(ROOT / "datasets/sample-generation.json")
    result = evaluate_generation(
        dataset, Generator(), judge=Judge(), judge_settings=settings
    )

    assert result.judge_settings == settings
    assert result.per_query["g001"].judged.groundedness.evidence == ["d1"]
    assert result.per_query["g001"].deterministic["citation_presence"] == 0
    assert "citation_validity" not in result.per_query["g001"].deterministic
    assert result.aggregate.judged["groundedness"].mean == 0.5
    assert result.aggregate.deterministic["abstention_accuracy"].count == 3
    assert result.aggregate.deterministic["abstention_accuracy"].mean == pytest.approx(
        2 / 3
    )


def test_invalid_generation_labels_are_rejected(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            {
                "dataset_name": "test",
                "version": "1",
                "queries": [
                    {
                        "query_id": "bad",
                        "query": "Question?",
                        "answerable": False,
                        "reference_answers": ["surprise"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="bad"):
        load_generation_dataset(path)


def test_generator_error_names_query():
    class BrokenGenerator(BaseGenerator):
        def generate(self, query):
            return {"answer": "invalid return type"}

    dataset = load_generation_dataset(ROOT / "datasets/sample-generation.json")
    with pytest.raises(GenerationError, match="g001"):
        evaluate_generation(dataset, BrokenGenerator())


def test_configured_judge_settings_and_evidence_survive_save(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "sample_judge.py").write_text(
        "from ragbench.generation import BaseGenerationJudge, JudgeAssessment, Judgment\n"
        "class FixtureJudge(BaseGenerationJudge):\n"
        "    def judge(self, sample, output, settings):\n"
        "        assert settings.model == 'judge-fixture'\n"
        "        assert settings.prompt == 'Check evidence.'\n"
        "        assert sample.reference_answers\n"
        "        score = Judgment(score=0.75, explanation='Supported', evidence=[output.context[0].doc_id])\n"
        "        return JudgeAssessment(correctness=score, groundedness=score, relevance=score)\n",
        encoding="utf-8",
    )
    config = yaml.safe_load((ROOT / "configs/example-generation.yaml").read_text())
    config["dataset"]["path"] = str(ROOT / "datasets/sample-generation.json")
    config["output"]["directory"] = "results"
    settings = {"model": "judge-fixture", "prompt": "Check evidence.", "version": "2"}
    config["evaluation"]["judge"] = {
        "module": "sample_judge",
        "class": "FixtureJudge",
        "settings": settings,
    }
    config_path = tmp_path / "generation.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["run", "--config", str(config_path)]) == 0
    output = capsys.readouterr().out
    assert "Judge assessments ('judge-fixture', version 2)" in output
    run_id = output.splitlines()[0].removeprefix("Run ID: ")
    path = tmp_path / "results" / run_id / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["judge_settings"] == settings
    assert (
        report["metadata"]["config"]["evaluation"]["judge"]
        == config["evaluation"]["judge"]
    )
    assert report["per_query"]["g001"]["judged"]["groundedness"] == {
        "score": 0.75,
        "explanation": "Supported",
        "evidence": ["glossary"],
    }
    assert report["per_query"]["g003"]["judged"] is None
    assert report["aggregate"]["judged"]["relevance"] == {"mean": 0.75, "count": 2}

    assert main(["report", "--run-id", run_id, "--runs-dir", str(path.parents[1])]) == 0
    assert "Judge assessments" in capsys.readouterr().out
    assert main(["compare", run_id, run_id, "--runs-dir", str(path.parents[1])]) == 1
    assert "compare requires two retrieval runs" in capsys.readouterr().err


def test_judge_rejects_malformed_model_output():
    from ragbench.generation import JudgeSettings

    class Generator(BaseGenerator):
        def generate(self, query):
            return Answer(answer="The answer")

    class InvalidJudge(BaseGenerationJudge):
        def judge(self, sample, output, settings):
            grade = Judgment.model_construct(
                score=1.5, explanation="unvalidated model output"
            )
            return JudgeAssessment.model_construct(
                correctness=grade, groundedness=grade, relevance=grade
            )

    dataset = load_generation_dataset(ROOT / "datasets/sample-generation.json")
    settings = JudgeSettings(model="fixture", prompt="Check evidence", version="1")
    with pytest.raises(GenerationError, match="judge failed for query 'g001'"):
        evaluate_generation(
            dataset, Generator(), judge=InvalidJudge(), judge_settings=settings
        )

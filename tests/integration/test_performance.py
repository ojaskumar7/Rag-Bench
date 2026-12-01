import json
from pathlib import Path

import pytest
import yaml

from ragbench import BaseRetriever, RetrievedDocument
from ragbench.cli import main
from ragbench.generation import Answer, BaseGenerator, load_generation_dataset
from ragbench.performance import PerformanceSettings, benchmark
from ragbench.performance.measurement import latency_summary

ROOT = Path(__file__).resolve().parents[2]


def test_percentiles_are_interpolated_from_observations():
    summary = latency_summary([40, 10, 20, 30])

    assert summary.count == 4
    assert summary.p50_ms == 25
    assert summary.p95_ms == pytest.approx(38.5)
    assert summary.p99_ms == pytest.approx(39.7)
    assert latency_summary([]).p95_ms is None


def test_pipeline_reports_timing_usage_and_outcomes():
    class Retriever(BaseRetriever):
        def retrieve(self, query, k):
            return [RetrievedDocument(doc_id="context", rank=1)]

        def retrieve_with_timeout(self, query, k, timeout_seconds):
            assert 0 < timeout_seconds <= 1
            if "published" in query:
                raise TimeoutError("deadline")
            return self.retrieve(query, k)

    class Generator(BaseGenerator):
        def generate(self, query):
            raise AssertionError("pipeline should pass context")

        def generate_with_context(self, query, ranking, timeout_seconds=None):
            assert ranking[0].doc_id == "context"
            assert 0 < timeout_seconds <= 1
            if "component" in query:
                raise ValueError("example failure")
            return Answer(
                answer="answer", usage={"output_tokens": 3, "estimated_cost_usd": 0.01}
            )

    dataset = load_generation_dataset(ROOT / "datasets/sample-generation.json")
    report = benchmark(
        dataset,
        PerformanceSettings(
            type="performance",
            mode="end_to_end",
            iterations=2,
            warmup_iterations=1,
            concurrency=2,
            profile="burst",
            timeout_seconds=1,
        ),
        retriever=Retriever(),
        generator=Generator(),
    )

    assert len(report.warmup) == 3
    assert len(report.observations) == 6
    assert [item.outcome for item in report.observations] == [
        "success",
        "error",
        "timeout",
    ] * 2
    assert (
        report.summary.successes
        == report.summary.timeouts
        == report.summary.errors
        == 2
    )
    assert report.summary.timeout_rate == pytest.approx(1 / 3)
    assert report.summary.latency["generation"].count == 2
    assert report.summary.latency["end_to_end"].count == 2
    assert "generation" not in report.observations[2].stage_ms
    assert report.summary.usage["output_tokens"].total == 6
    assert report.summary.usage["estimated_cost_usd"].count == 2
    assert report.environment.python_version
    assert report.summary.requests_per_second >= report.summary.successes_per_second > 0


def test_configured_performance_report_can_be_reopened(tmp_path, capsys):
    config = yaml.safe_load((ROOT / "configs/example-performance.yaml").read_text())
    config["dataset"]["path"] = str(ROOT / "datasets/sample-retrieval.json")
    runs = tmp_path / "results"
    config["output"]["directory"] = str(runs)
    path = tmp_path / "perf.yaml"
    path.write_text(yaml.safe_dump(config))

    assert main(["run", "--config", str(path)]) == 0
    output = capsys.readouterr().out
    run_id = output.splitlines()[0].removeprefix("Run ID: ")
    assert "p95" in output
    report = json.loads((runs / run_id / "report.json").read_text())
    assert report["metadata"]["config"]["evaluation"]["concurrency"] == 2
    assert report["summary"]["successes"] == 5
    assert report["environment"]["context"]["network"] == "local"
    assert main(["report", "--run-id", run_id, "--runs-dir", str(runs)]) == 0
    assert "Performance benchmark" in capsys.readouterr().out


def test_steady_workload_runs_requests_concurrently_and_preserves_iteration_order():
    from threading import Barrier

    from ragbench import load_dataset

    class ConcurrentRetriever(BaseRetriever):
        barrier = Barrier(2, timeout=3)

        def retrieve(self, query, k):
            self.barrier.wait()
            return []

    dataset = load_dataset(ROOT / "datasets/sample-retrieval.json")
    report = benchmark(
        dataset,
        PerformanceSettings(
            mode="retrieval", iterations=4, warmup_iterations=2, concurrency=2
        ),
        retriever=ConcurrentRetriever(),
    )

    assert all(item.outcome == "success" for item in report.warmup)
    assert report.summary.successes == 4
    assert [item.iteration for item in report.observations] == [1, 2, 3, 4]


def test_serial_generation_preserves_adapter_thread_and_reports_missing_usage():
    from threading import get_ident

    calling_thread = get_ident()

    class Generator(BaseGenerator):
        def generate(self, query):
            assert get_ident() == calling_thread
            return Answer(
                answer="example", usage={"input_tokens": 4, "total_tokens": False}
            )

    dataset = load_generation_dataset(ROOT / "datasets/sample-generation.json")
    report = benchmark(
        dataset,
        PerformanceSettings(mode="generation", iterations=1, warmup_iterations=0),
        generator=Generator(),
    )

    assert report.warmup == []
    assert report.summary.successes == 3
    assert report.summary.latency["generation"].count == 3
    assert report.summary.usage["input_tokens"].total == 12
    assert "total_tokens" not in report.summary.usage

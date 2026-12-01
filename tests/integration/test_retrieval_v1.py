import json

import pytest
import yaml

from ragbench import BaseRetriever, RetrievedDocument, run_experiment
from ragbench.core.exceptions import ConfigError
from ragbench.storage.file_store import load_run, save_run


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "checkpoint7_adapter.py").write_text(
        "from ragbench import BaseRetriever, RetrievedDocument\n"
        "class Retriever(BaseRetriever):\n"
        "    def retrieve(self, query, k):\n"
        "        raise AssertionError('timeout method expected')\n"
        "    def retrieve_with_timeout(self, query, k, timeout_seconds):\n"
        "        assert timeout_seconds == 0.5\n"
        "        if query == 'timeout':\n"
        "            raise TimeoutError('search timed out')\n"
        "        assert query == 'ok'\n"
        "        return [RetrievedDocument(doc_id='doc', rank=1, metadata={'source': 'local'})]\n"
        "def coverage(sample, ranking, k):\n"
        "    return float(bool(ranking) and ranking[0].metadata['source'] == 'local')\n",
        encoding="utf-8",
    )
    queries = [
        {
            "query_id": query,
            "query": query,
            "relevant_documents": [{"doc_id": "doc", "relevance": 1}],
            "tags": tags,
            "metadata": {"topic": "retrieval"},
        }
        for query, tags in [
            ("ok", ["included", "short"]),
            ("timeout", ["included"]),
            ("excluded", ["excluded"]),
        ]
    ]
    (tmp_path / "data.json").write_text(
        json.dumps({"dataset_name": "sample", "version": "1", "queries": queries}),
        encoding="utf-8",
    )
    config = {
        "experiment": {"name": "filtered"},
        "dataset": {"path": "data.json"},
        "retriever": {
            "adapter": "custom",
            "module": "checkpoint7_adapter",
            "class": "Retriever",
            "timeout_seconds": 0.5,
        },
        "evaluation": {
            "type": "retrieval",
            "k_values": [1],
            "metrics": ["coverage"],
            "custom_metrics": {"coverage": "checkpoint7_adapter.coverage"},
            "include_tags": ["included"],
            "slice_by_tag": True,
            "on_error": "continue",
            "include_metadata": True,
        },
        "output": {"directory": "results", "formats": ["json"]},
    }
    path = tmp_path / "run.yaml"
    return config, path


def test_filtered_run_records_failures_slices_and_metadata(setup_run):
    config, path = setup_run
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = run_experiment(path)

    assert result.aggregate == {1: {"coverage": 1.0}}
    assert result.per_query == {"ok": result.aggregate}
    assert result.slices["included"].query_count == 1
    assert result.slices["short"].aggregate == result.aggregate
    assert result.failures["timeout"].kind == "timeout"
    assert result.skipped == {"excluded": "no matching include_tags"}
    assert result.query_metadata["ok"] == {"topic": "retrieval"}
    assert result.document_metadata["ok"]["doc"] == {"source": "local"}
    directory = path.parent / "results"
    save_run(result, directory)
    assert load_run(str(result.metadata.run_id), directory) == result


def test_all_skipped_run_has_no_aggregate(setup_run):
    config, path = setup_run
    config["evaluation"]["include_tags"] = ["absent"]
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = run_experiment(path)

    assert result.aggregate == {}
    assert set(result.skipped) == {"ok", "timeout", "excluded"}
    directory = path.parent / "results"
    save_run(result, directory)
    assert load_run(str(result.metadata.run_id), directory) == result


def test_timeout_requires_adapter_support(setup_run):
    config, path = setup_run
    config["evaluation"]["metrics"] = ["recall"]
    config["evaluation"].pop("custom_metrics")
    config["retriever"].update(
        module="ragbench.adapters.example", **{"class": "ExampleRetriever"}
    )
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigError, match="retrieve_with_timeout"):
        run_experiment(path)


def test_fail_fast_remains_default(setup_run):
    from ragbench import RetrievalError

    config, path = setup_run
    config["evaluation"].pop("on_error")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(RetrievalError, match="search timed out"):
        run_experiment(path)


def test_comparison_does_not_gate_different_scored_queries(setup_run):
    from decimal import Decimal

    from ragbench.reporting.comparison import render_comparison

    config, path = setup_run
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    baseline = run_experiment(path)
    candidate = baseline.model_copy(
        update={
            "per_query": {"other": {1: {"coverage": 0.0}}},
            "aggregate": {1: {"coverage": 0.0}},
        }
    )

    text, regressed = render_comparison(baseline, candidate, Decimal(0))

    assert "scored query IDs differ" in text
    assert "-1.0000" in text
    assert not regressed


def test_report_is_saved_when_every_attempt_fails(setup_run, capsys):
    from ragbench.cli import main

    config, path = setup_run
    data_path = path.parent / "data.json"
    source = json.loads(data_path.read_text(encoding="utf-8"))
    source["queries"] = [
        query for query in source["queries"] if query["query_id"] == "timeout"
    ]
    data_path.write_text(json.dumps(source), encoding="utf-8")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert main(["run", "--config", str(path)]) == 1

    output = capsys.readouterr()
    run_id = output.out.splitlines()[0].removeprefix("Run ID: ")
    assert "No queries scored" in output.err
    result = load_run(run_id, path.parent / "results")
    assert result.failures["timeout"].kind == "timeout"


def test_public_contract_imports():
    from ragbench import (
        Dataset,
        DatasetError,
        MetricError,
        QuerySample,
        RAGBenchError,
        RelevantDocument,
        ReportError,
        RetrievalError,
        RetrievalEvaluation,
        RetrievalMetric,
        RunResult,
        evaluate_retrieval,
        load_dataset,
        run_experiment,
        run_retrieval,
    )

    assert all(
        callable(symbol)
        for symbol in (
            BaseRetriever,
            Dataset,
            QuerySample,
            RelevantDocument,
            RetrievedDocument,
            RetrievalEvaluation,
            RunResult,
            evaluate_retrieval,
            load_dataset,
            run_experiment,
            run_retrieval,
        )
    )
    assert RetrievalMetric is not None
    assert all(
        issubclass(error, RAGBenchError)
        for error in (
            ConfigError,
            DatasetError,
            MetricError,
            ReportError,
            RetrievalError,
        )
    )


def test_terminal_report_shows_slices_failures_and_skips(setup_run):
    from ragbench.reporting.terminal import render_terminal

    config, path = setup_run
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    text = render_terminal(run_experiment(path))

    assert "Tag 'short' (1 scored)" in text
    assert "'timeout' [timeout]" in text
    assert "'excluded': no matching include_tags" in text


def test_sqlite_example_searches_index_and_respects_timeout():
    from contextlib import closing

    from examples.sqlite_retriever import SQLiteRetriever

    with closing(
        SQLiteRetriever({"one": "rare keyword", "two": "different words"})
    ) as adapter:
        ranking = adapter.retrieve_with_timeout("rare", 1, 1.0)
        assert [doc.doc_id for doc in ranking] == ["one"]
        assert adapter.retrieve("unmatched", 1) == []
        with pytest.raises(TimeoutError):
            adapter.retrieve_with_timeout("rare", 1, 1e-30)

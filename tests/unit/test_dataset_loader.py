import json

import pytest

from examples.basic_retriever import SAMPLE_DATASET
from ragbench.core.exceptions import DatasetError
from ragbench.core.models import Dataset
from ragbench.datasets import load_dataset


def test_load_sample_dataset():
    dataset = load_dataset(str(SAMPLE_DATASET))

    assert isinstance(dataset, Dataset)
    assert dataset.queries[0].query_id == "q001"


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        (b'{\n"queries": ]', "invalid JSON at line 2, column 12"),
        (b"\xff", "invalid UTF-8 at byte 1"),
        (b'{"metadata": {"score": NaN}}', "NaN is not a JSON number"),
        (b"[]", "dataset: Input should be a valid dictionary"),
        (b'{"queries": {}}', "queries: Input should be a valid list"),
    ],
)
def test_unusable_dataset_reports_path(tmp_path, content, diagnostic):
    path = tmp_path / "bad.json"
    path.write_bytes(content)

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert str(path) in str(error.value)
    assert diagnostic in str(error.value)


def test_missing_dataset_reports_path(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(DatasetError, match="could not read dataset") as error:
        load_dataset(path)

    assert str(path) in str(error.value)


def test_invalid_dataset_reports_query_and_nested_field_paths(tmp_path):
    path = tmp_path / "invalid.json"
    data = json.loads(SAMPLE_DATASET.read_bytes())
    query = data["queries"][0]
    query["query"] = ""
    query["relevant_documents"][1]["relevance"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    message = str(error.value)
    assert str(path) in message
    assert "queries[0].query (query_id='q001')" in message
    assert "queries[0].relevant_documents[1].relevance (query_id='q001')" in message


def test_empty_ground_truth_reports_query(tmp_path):
    path = tmp_path / "invalid.json"
    data = json.loads(SAMPLE_DATASET.read_bytes())
    data["queries"][0]["relevant_documents"] = []
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError) as error:
        load_dataset(path)

    assert "queries[0].relevant_documents (query_id='q001')" in str(error.value)

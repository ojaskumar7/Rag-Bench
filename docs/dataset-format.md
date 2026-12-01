# Retrieval dataset format

The MVP accepts JSON datasets. A `Dataset` has a nonblank string `dataset_name`, a nonblank string `version`, and a nonempty `queries` array. It can include a string `description` and a `metadata` object. Run metadata will record the dataset version and content hash.

Records reject unknown fields and require JSON values of the documented types. Use `metadata` for additional fields.

A `QuerySample` has a unique nonblank string `query_id`, nonblank `query` text, and a nonempty `relevant_documents` array. It can include a `tags` array of strings and a `metadata` object. Each `RelevantDocument` has a nonblank string `doc_id` and a strictly positive integer `relevance`. The MVP lists only judged relevant documents. A document ID may appear once per query and may recur across queries. IDs are case-sensitive and compared as supplied. Source document text lives with the system under test.

## Valid dataset

```json
{
  "dataset_name": "sample-retrieval",
  "version": "1.0",
  "queries": [
    {
      "query_id": "q001",
      "query": "What is retrieval augmented generation?",
      "relevant_documents": [
        {"doc_id": "doc_101", "relevance": 2},
        {"doc_id": "doc_205", "relevance": 1}
      ]
    }
  ]
}
```

## Invalid dataset

```json
{
  "dataset_name": "sample-retrieval",
  "version": "1.0",
  "queries": [
    {
      "query_id": "q001",
      "query": "What is retrieval augmented generation?",
      "relevant_documents": []
    }
  ]
}
```

The validator rejects query `q001` at `queries[0].relevant_documents` because ordinary retrieval evaluation requires ground truth for every query.

## Load a dataset from Python

```python
from ragbench.datasets import load_dataset

dataset = load_dataset("datasets/sample-retrieval.json")
```

`load_dataset` accepts a string path or `pathlib.Path` and returns a validated `Dataset` from a UTF-8 JSON file. It raises `ragbench.core.exceptions.DatasetError` when reading, parsing, or validating fails. Syntax errors include a line and column. Record errors include field paths and the query ID when available.

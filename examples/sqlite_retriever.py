"""Evaluate a SQLite FTS5 full-text index against the sample dataset."""

import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from time import monotonic

from ragbench import (
    BaseRetriever,
    RetrievedDocument,
    evaluate_retrieval,
    load_dataset,
    run_retrieval,
)


class SQLiteRetriever(BaseRetriever):
    def __init__(self, documents: Mapping[str, str]) -> None:
        self.connection = sqlite3.connect(":memory:")
        try:
            self.connection.execute(
                "CREATE VIRTUAL TABLE documents USING fts5(doc_id UNINDEXED, body)"
            )
            self.connection.executemany(
                "INSERT INTO documents(doc_id, body) VALUES (?, ?)", documents.items()
            )
        except sqlite3.Error:
            self.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def retrieve(self, query: str, k: int) -> list[RetrievedDocument]:
        terms = re.findall(r"\w+", query)
        if not terms:
            return []

        match = " OR ".join(f'"{term}"' for term in terms)
        rows = self.connection.execute(
            "SELECT doc_id, bm25(documents) FROM documents "
            "WHERE documents MATCH ? ORDER BY 2, 1 LIMIT ?",
            (match, k),
        ).fetchall()
        return [
            RetrievedDocument(
                doc_id=doc_id,
                rank=rank,
                score=score,
                metadata={"engine": "sqlite_fts5"},
            )
            for rank, (doc_id, score) in enumerate(rows, start=1)
        ]

    def retrieve_with_timeout(
        self, query: str, k: int, timeout_seconds: float
    ) -> list[RetrievedDocument]:
        deadline = monotonic() + timeout_seconds

        def expired() -> bool:
            return monotonic() >= deadline

        self.connection.set_progress_handler(expired, 100)
        try:
            if expired():
                raise TimeoutError("SQLite FTS5 search exceeded its deadline")
            ranking = self.retrieve(query, k)
            if expired():
                raise TimeoutError("SQLite FTS5 search exceeded its deadline")
            return ranking
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError(
                    "SQLite FTS5 search exceeded its deadline"
                ) from error
            raise
        finally:
            self.connection.set_progress_handler(None, 0)


if __name__ == "__main__":
    sample = Path(__file__).resolve().parents[1] / "datasets" / "sample-retrieval.json"
    dataset = load_dataset(sample)
    documents = {
        "doc_101": "Retrieval augmented generation combines document retrieval with generation.",
        "doc_205": "A retrieval system ranks the documents that are relevant to a query.",
        "doc_999": "A database transaction can be rolled back.",
    }
    with closing(SQLiteRetriever(documents)) as retriever:
        rankings = run_retrieval(dataset, retriever, k=3)
    scores = evaluate_retrieval(dataset, rankings, [1, 3])
    print(scores.aggregate)

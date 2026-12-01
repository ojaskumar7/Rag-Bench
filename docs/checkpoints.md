# Implementation checkpoints

## Checkpoint 0 · Design baseline

Reviewed the scope, package layout, data models, retriever interface, and metric policies in the project plan. The [architecture](architecture.md) documents how to connect an adapter and how evaluators consume vendor-independent rankings. The [dataset format](dataset-format.md) gives complete valid and invalid examples.

The MVP requires positive integer grades, rejects duplicate retrieval results, and uses `K` as the precision denominator even for short lists. The architecture records per-query failure handling and how aggregate scores are calculated. These decisions establish the contracts that the package and metric tests will exercise in later checkpoints.

Verification is at the design level. Both JSON examples were parsed, and their expected validity was checked against the documented rules. The next checkpoint covers the Python package and core models.

## Checkpoint 1 · Core contracts

Created the installable `src/ragbench` package with Pydantic models, a public exception base, and the abstract `BaseRetriever` interface. Added a sample dataset and a deterministic adapter that imports the installed library and returns ranked document IDs. The README records how to install and run it.

The models enforce field types, reject unknown fields, and check uniqueness within datasets and queries. The package declares Python 3.11 or later and Pydantic as its sole runtime dependency. Package metadata reserves rights pending selection of a distribution license.

Verified an editable install from a clean Git clone on Python 3.12 using locally cached dependencies because PyPI was unreachable. The 15 tests passed, Ruff lint and formatting checks passed, and the example returned `doc_101` and `doc_205` in order. Checkpoint 2 covers the dataset loader and its diagnostics.

# Implementation checkpoints

## Checkpoint 0 · Design baseline

Reviewed the scope, package layout, data models, retriever interface, and metric policies in the project plan. The [architecture](architecture.md) documents how to connect an adapter and how evaluators consume vendor-independent rankings. The [dataset format](dataset-format.md) gives complete valid and invalid examples.

The MVP requires positive integer grades, rejects duplicate retrieval results, and uses `K` as the precision denominator even for short lists. The architecture records per-query failure handling and how aggregate scores are calculated. These decisions establish the contracts that the package and metric tests will exercise in later checkpoints.

Verification is at the design level. Both JSON examples were parsed, and their expected validity was checked against the documented rules. The next checkpoint covers the Python package and core models.

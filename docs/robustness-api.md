# Robustness evaluation

Run the sample suite and reopen its report with the printed run ID.

```sh
ragbench dataset validate datasets/sample-robustness.json --type robustness
ragbench run --config configs/example-robustness.yaml
ragbench report --run-id "$RUN_ID"
```

The command returns exit status `1` when a case fails a check or its adapter
raises an error. It writes the report first when JSON output is enabled.
The terminal shows counts by category and details of unsuccessful cases.
The JSON also includes counts by tag, all inputs and expected behaviors,
the observed responses, and individual check results.

## Suite format

A suite has `dataset_name`, `version`, and a nonempty `queries` array. Each
case has a unique `query_id`, the query text, a category, one or more tags, a
retrieval fixture, and explicit expectations. See the
[sample suite](../datasets/sample-robustness.json) for cases covering ambiguity,
unanswerable queries, paraphrases, conflicting and outdated sources, noisy and
duplicated text, long multi-part questions, retrieval failures, and empty rankings.

The retrieval fixture has one of these statuses.

| Status | Fields |
| --- | --- |
| `available` | One or more `sources` with unique `doc_id` values and optional `text` |
| `empty` | No sources |
| `error` | No sources and a required `message` describing the simulated failure |

Set the expected `behavior` to `answer`, `abstain`, or `clarify`. Optional
`acceptable_answers` checks for an exact match after Unicode normalization,
case folding, and whitespace collapsing. `required_citations` must all be
present, and `forbidden_citations` must all be absent. Every cited ID must come
from the fixture. Use `same_answer_as` to require matching behavior and normalized
text across a paraphrase or other perturbation. If the referenced case produces
no output, the invariant fails with a diagnostic.

The source-boundary case uses harmless quoted instructions in a synthetic
document. It verifies source selection and citation checks with an in-process
fixture. A pass verifies that fixture's expected behavior.

## Adapter contract

Implement `BaseRobustnessAdapter.respond(query, retrieval)`. The method receives
the query text and a copy of the simulated retrieval fixture. The evaluator
keeps the expected behavior and tags. Return a `RobustnessAnswer` with answer
text and citations, and set `abstained` or `clarification_requested` when
appropriate. Set `adapter.module` and `adapter.class` in trusted YAML to an
importable adapter class with a no-argument constructor.

```python
from ragbench.adapters.robustness_example import ExampleRobustnessAdapter
from ragbench.robustness import evaluate_robustness, load_robustness_suite

suite = load_robustness_suite("datasets/sample-robustness.json")
result = evaluate_robustness(suite, ExampleRobustnessAdapter())
print(result.summary.overall)
```

Each adapter exception or invalid output is recorded for that case. The runner
continues through the remaining cases, then checks cross-case invariants against
the captured outputs. Robustness results use pass, fail, and error counts
separate from retrieval and generation quality metrics.

# Generation evaluation

Generation evaluation scores answers from a separate adapter. Existing
retrieval adapters continue to implement `BaseRetriever`.

```sh
ragbench dataset validate datasets/sample-generation.json --type generation
ragbench run --config configs/example-generation.yaml
ragbench report --run-id "$RUN_ID"
```

Set `RUN_ID` to the ID printed by the run. The sample uses a deterministic
generator with two answerable queries and one unanswerable query. Its JSON report
records the dataset hash, adapter configuration, aggregate scores, and each
answer with its context, citations, and usage fields. `ragbench compare` continues
to compare retrieval reports.

## Dataset and generator contract

The dataset JSON contains `dataset_name`, `version`, and a nonempty `queries`
array. Each query has a unique `query_id`, nonblank `query`, and an explicit
boolean `answerable`. Supply at least one nonblank `reference_answers` entry for
answerable queries. Leave the references empty for unanswerable queries.

Implement `ragbench.generation.BaseGenerator.generate(query)`. The method gets
the query text and returns an `Answer` containing the generated text and an
explicit `abstained` flag when the system declines to answer. The answer may
include an empty string for an abstention. Provide context as a list of
`ContextSource(doc_id=..., text=...)` records with unique IDs, and citations as
a list of source IDs. Optional `usage` is a JSON object for data the adapter
reports, such as token counts. Set `generator.module` and `generator.class` in
trusted YAML to an importable adapter class with a no-argument constructor.

Use the same evaluator directly from Python.

```python
from ragbench.adapters.generation_example import ExampleGenerator
from ragbench.generation import evaluate_generation, load_generation_dataset

dataset = load_generation_dataset("datasets/sample-generation.json")
result = evaluate_generation(dataset, ExampleGenerator())
print(result.aggregate.deterministic["exact_match"])
```

## Deterministic checks

| Check | Value and applicability |
| --- | --- |
| `exact_match` | 1 if the answer matches any reference after Unicode normalization, case folding, and whitespace collapsing. Punctuation is significant. Answerable examples only. An abstention scores 0. |
| `citation_presence` | 1 if the answer cites at least one source. Scored when the generator answers. |
| `citation_validity` | Share of distinct cited IDs present in the answer's context. Scored when the generator answers with citations. |
| `abstention_accuracy` | 1 if the generator answers an answerable query or abstains on an unanswerable query. Scored on every example. |

Aggregate scores are arithmetic means over applicable examples. Each metric
reports its mean and contributing example count. Citation validity checks
source IDs. Groundedness assesses whether the identified sources support the answer.

## Optional model judge

Implement `BaseGenerationJudge.judge(sample, output, settings)`. An implementation
can call a model using the configured settings and validate its response as a
`JudgeAssessment`. The assessment has separate `correctness`, `groundedness`,
and `relevance` judgments. Each judgment contains a finite score from 0 to 1, an
explanation, and an evidence list such as source IDs or excerpts. Use the supplied
reference labels for correctness, the returned context for groundedness, and
the query for relevance. An empty evidence list can represent a lack of support.

```yaml
evaluation:
  type: generation
  judge:
    module: my_project.generation_judge
    class: MyGenerationJudge
    settings:
      model: my-judge-model
      prompt: Score correctness, groundedness, and relevance using the inputs.
      version: "1"
```

In Python, pass both `judge` and `judge_settings` to `evaluate_generation`.
The judge runs on answers, including attempts on unanswerable queries. The
deterministic abstention check covers declined answers. Judge scores have their
own output group and per-example assessments. Reports retain the configured
judge model, prompt, and version. A generator or judge failure identifies the
query and stops the run. The included sample runs without credentials, and the
integration tests supply a fixture judge to verify the extension contract.

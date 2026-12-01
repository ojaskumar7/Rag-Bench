# Performance evaluation

Run the sample benchmark and reopen its saved report using the printed run ID.

```sh
ragbench run --config configs/example-performance.yaml
ragbench report --run-id "$RUN_ID"
```

The output shows throughput, outcomes, and p50/p95/p99 latency. The JSON report
also includes the workload settings, environment, and every raw observation.

## Workload settings

Use `evaluation.type: performance` and one of these modes.

| Mode | Input and adapter contract |
| --- | --- |
| `retrieval` | Retrieval dataset and a `retriever` implementing `BaseRetriever`. Set `evaluation.k` for the requested ranking size. |
| `generation` | Generation dataset and a `generator` implementing `BaseGenerator.generate`. The measured call includes any work performed inside that method. |
| `end_to_end` | Generation dataset, a retriever, and a generator implementing `generate_with_context(query, ranking, timeout_seconds=None)`. The generator receives the validated ranking as a tuple. |

Each adapter is configured with an importable `module` and `class`. Use trusted
configurations because the runner imports and constructs the configured classes.
Each iteration makes one pass over the dataset in order. Defaults are one warm-up
iteration, ten measured iterations, concurrency one, and the `steady` profile.
Set `warmup_iterations: 0` to measure a cold workload.

- `steady` starts another request when a worker becomes available.
- `burst` runs groups of up to `concurrency` requests and waits for the group to
  finish before starting the next. Both profiles can have fewer requests in flight
  at the end of a phase.
- A single worker runs on the caller's thread. Higher concurrency shares the same
  adapter instances between worker threads. Use thread-safe adapters for that mode.
- `timeout_seconds` optionally sets a request budget. A timed retriever implements
  `retrieve_with_timeout`. A timed standalone generator implements
  `generate_with_timeout(query, timeout_seconds)`. A composed pipeline passes
  the remaining budget to each stage. Adapters enforce cancellation and raise
  `TimeoutError`. The runner records late returns as timeouts once they finish.

The Python API supports the same workload settings.

```python
from ragbench import load_dataset
from ragbench.adapters.example import ExampleRetriever
from ragbench.performance import PerformanceSettings, benchmark

dataset = load_dataset("datasets/sample-retrieval.json")
settings = PerformanceSettings(mode="retrieval", k=3, iterations=5, concurrency=2)
result = benchmark(dataset, settings, retriever=ExampleRetriever())
print(result.summary)
```

## Measurement boundaries

- Stage latency uses a monotonic clock around each adapter call. Ranking and
  answer validation occur outside the individual stage timers.
- End-to-end time runs from request execution through retrieval, generation,
  and output validation. Requests are timed when a worker begins execution.
- Throughput uses measured wall time across all requests, including dispatch and
  synchronization, divided into attempted and successful requests per second.
  Dataset loading, adapter construction, warm-up, and report writing happen
  outside the measured interval.
- Warm-up observations are stored separately. Each measured observation records
  iteration, query ID, stage durations, total duration, and outcome. Timeout
  and error rates use all measured attempts. Latency percentiles use successful
  timings, with linear interpolation at rank `(n − 1) × percentile`.
- Usage is read from an answer's `usage` object when available. Recognized fields
  are integer `input_tokens`, `output_tokens`, `total_tokens`, and numeric
  `estimated_cost_usd`. Totals include successful requests that supplied each
  field. The contributing count shows coverage.

Reports record the dataset hash, adapter classes, workload settings, operating
system, machine architecture, Python version, and logical CPU count. Add details
such as hardware, network, model, and service settings under
`evaluation.environment` as strings. Compare results taken under equivalent
conditions. The `compare` command currently handles retrieval quality reports.

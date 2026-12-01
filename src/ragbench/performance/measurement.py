"""Calculate benchmark summaries from raw observations."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from math import ceil, floor

from ragbench.performance.models import (
    LatencySummary,
    Observation,
    PerformanceSummary,
    UsageTotal,
)


def latency_summary(observations: Sequence[float]) -> LatencySummary:
    if not observations:
        return LatencySummary(count=0)

    ordered = sorted(observations)

    def percentile(fraction: float) -> float:
        rank = fraction * (len(ordered) - 1)
        left = floor(rank)
        return ordered[left] + (ordered[ceil(rank)] - ordered[left]) * (rank - left)

    return LatencySummary(
        count=len(ordered),
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        p99_ms=percentile(0.99),
    )


def summarize(
    observations: list[Observation], elapsed_seconds: float, mode: str
) -> PerformanceSummary:
    counts = Counter(item.outcome for item in observations)
    requests = len(observations)
    successes = [item for item in observations if item.outcome == "success"]
    stages = (
        ("retrieval", "generation", "end_to_end") if mode == "end_to_end" else (mode,)
    )
    latency = {
        stage: latency_summary([item.stage_ms[stage] for item in successes])
        for stage in stages
    }
    usage: dict[str, list[int | float]] = defaultdict(list)
    for item in successes:
        for name, value in item.usage.items():
            usage[name].append(value)

    return PerformanceSummary(
        elapsed_seconds=elapsed_seconds,
        requests=requests,
        successes=counts["success"],
        timeouts=counts["timeout"],
        errors=counts["error"],
        timeout_rate=counts["timeout"] / requests,
        error_rate=counts["error"] / requests,
        requests_per_second=requests / elapsed_seconds,
        successes_per_second=counts["success"] / elapsed_seconds,
        latency=latency,
        usage={
            name: UsageTotal(total=sum(values), count=len(values))
            for name, values in usage.items()
        },
    )

"""Render a performance report from its saved measurements and summaries."""

from ragbench.performance.experiment import PerformanceRunResult


def render_performance(result: PerformanceRunResult) -> str:
    settings = result.settings
    summary = result.summary
    lines = [
        f"Performance benchmark {result.metadata.config.experiment.name!r}",
        f"Mode: {settings.mode}, profile: {settings.profile}, concurrency: {settings.concurrency}",
        f"Dataset {result.metadata.dataset_name!r} (version {result.metadata.dataset_version})",
        f"Warm-up requests: {len(result.warmup)}",
        f"Measured requests: {summary.requests} in {summary.elapsed_seconds:.6f} s",
        f"Successes: {summary.successes}, timeouts: {summary.timeouts} ({summary.timeout_rate:.1%}), "
        f"errors: {summary.errors} ({summary.error_rate:.1%})",
        f"Requests/s: {summary.requests_per_second:.2f}, successful requests/s: {summary.successes_per_second:.2f}",
        "Successful latency (ms)",
        f"{'Stage':<14} {'n':>6} {'p50':>10} {'p95':>10} {'p99':>10}",
    ]
    for stage, latency in summary.latency.items():
        values = (latency.p50_ms, latency.p95_ms, latency.p99_ms)
        percentiles = [
            f"{value:>10.3f}" if value is not None else f"{'–':>10}" for value in values
        ]
        lines.append(f"{stage:<14} {latency.count:>6} " + " ".join(percentiles))
    if summary.usage:
        lines.append("Usage reported by successful requests")
        for key, total in summary.usage.items():
            lines.append(f"  {key}: {total.total:.6g} (n={total.count})")
    return "\n".join(lines)

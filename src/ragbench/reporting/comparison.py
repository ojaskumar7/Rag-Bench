"""Compare aggregate scores from two persisted retrieval runs."""

from decimal import Decimal

from ragbench.evaluation.result import RunResult


def render_comparison(
    baseline: RunResult, candidate: RunResult, max_drop: Decimal
) -> tuple[str, bool]:
    base = baseline.metadata
    other = candidate.metadata
    lines = [
        f"Baseline {base.run_id} ({base.config.experiment.name})",
        f"Candidate {other.run_id} ({other.config.experiment.name})",
    ]
    same_dataset = base.dataset_sha256 == other.dataset_sha256
    if not same_dataset:
        lines.extend(
            [
                f"Dataset SHA-256 differs: {base.dataset_sha256} -> {other.dataset_sha256}",
                "Regression checks skipped because dataset contents differ.",
            ]
        )
    same_queries = baseline.per_query.keys() == candidate.per_query.keys()
    if not same_queries:
        lines.append("Regression checks skipped because scored query IDs differ.")
    if base.ragbench_version != other.ragbench_version:
        lines.append(
            f"RAGBench version differs: {base.ragbench_version} -> {other.ragbench_version}"
        )

    base_config = base.config.model_dump(by_alias=True)
    other_config = other.config.model_dump(by_alias=True)
    for section in base_config:
        if base_config[section] != other_config[section]:
            lines.append(
                f"Config {section} differs: {base_config[section]!r} -> {other_config[section]!r}"
            )

    lines.append(f"Maximum allowed drop: {max_drop}")
    lines.append("     K     Metric   Baseline  Candidate      Delta")
    regressed = False
    comparable = False
    for k in sorted(baseline.aggregate.keys() | candidate.aggregate.keys()):
        before = baseline.aggregate.get(k, {})
        after = candidate.aggregate.get(k, {})
        for metric in sorted(before.keys() | after.keys()):
            left = before.get(metric)
            right = after.get(metric)
            row = f"{k:>6} {metric:>10} {_score(left):>10} {_score(right):>10}"
            if left is None or right is None:
                lines.append(f"{row} {'-':>10}  unavailable")
                continue

            comparable = True
            delta = Decimal(str(right)) - Decimal(str(left))
            same_metric = base.config.evaluation.custom_metrics.get(
                metric
            ) == other.config.evaluation.custom_metrics.get(metric)
            regression = (
                same_dataset and same_queries and same_metric and delta < -max_drop
            )
            regressed |= regression
            lines.append(
                f"{row} {delta:>+10.4f}"
                + (
                    "  regression"
                    if regression
                    else "  metric definition changed"
                    if not same_metric
                    else ""
                )
            )

    if not comparable:
        lines.append("No metric and cutoff pairs are shared.")
    return "\n".join(lines), regressed


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"

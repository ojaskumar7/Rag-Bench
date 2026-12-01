"""Render retrieval aggregates, slices, and query outcomes."""

from ragbench.evaluation.result import RunResult
from ragbench.evaluators.retrieval.evaluator import ScoresByK


def render_terminal(result: RunResult) -> str:
    metadata = result.metadata
    metrics = metadata.config.evaluation.metrics
    lines = [
        f"Experiment {metadata.config.experiment.name!r}",
        f"Dataset {metadata.dataset_name!r} (version {metadata.dataset_version}, "
        f"queries: {len(result.per_query)} scored, {len(result.failures)} failed, "
        f"{len(result.skipped)} skipped)",
        "Macro average",
        *_metric_table(result.aggregate, metrics),
    ]
    for tag, scores in result.slices.items():
        lines.extend(
            [
                f"Tag {tag!r} ({scores.query_count} scored)",
                *_metric_table(scores.aggregate, metrics),
            ]
        )
    if result.failures:
        lines.append("Failed queries")
        lines.extend(
            f"  {query_id!r} [{failure.kind}]: {failure.message}"
            for query_id, failure in result.failures.items()
        )
    if result.skipped:
        lines.append("Skipped queries")
        lines.extend(
            f"  {query_id!r}: {reason}" for query_id, reason in result.skipped.items()
        )
    return "\n".join(lines)


def _metric_table(aggregate: ScoresByK, metrics: list[str]) -> list[str]:
    if not aggregate:
        return ["No queries scored."]
    rows = [
        ["K", *metrics],
        *(
            [str(k), *(f"{scores[metric]:.4f}" for metric in metrics)]
            for k, scores in aggregate.items()
        ),
    ]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return [
        "  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    ]

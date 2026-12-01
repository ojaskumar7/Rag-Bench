"""Render the aggregate retrieval metrics as a terminal table."""

from ragbench.evaluation.result import RunResult


def render_terminal(result: RunResult) -> str:
    metadata = result.metadata
    metrics = metadata.config.evaluation.metrics
    rows = [
        ["K", *metrics],
        *(
            [str(k), *(f"{scores[metric]:.4f}" for metric in metrics)]
            for k, scores in result.aggregate.items()
        ),
    ]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines = [
        f"Experiment {metadata.config.experiment.name!r}",
        f"Dataset {metadata.dataset_name!r} (version {metadata.dataset_version}, "
        f"queries: {len(result.per_query)})",
        "Macro average",
    ]
    lines.extend(
        "  ".join(cell.rjust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    )
    return "\n".join(lines)

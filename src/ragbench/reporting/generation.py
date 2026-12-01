"""Render the aggregate scores for a generation run."""

from ragbench.generation.experiment import GenerationRunResult


def render_generation(result: GenerationRunResult) -> str:
    metadata = result.metadata
    lines = [
        f"Experiment {metadata.config.experiment.name!r}",
        f"Dataset {metadata.dataset_name!r} (version {metadata.dataset_version}, "
        f"queries: {len(result.per_query)})",
        "Deterministic checks",
    ]
    lines.extend(
        f"  {name}: {summary.mean:.4f} (n={summary.count})"
        for name, summary in result.aggregate.deterministic.items()
    )
    if result.judge_settings is not None:
        settings = result.judge_settings
        lines.append(
            f"Judge assessments ({settings.model!r}, version {settings.version})"
        )
        if not result.aggregate.judged:
            lines.append("  No answers judged.")
        lines.extend(
            f"  {name}: {summary.mean:.4f} (n={summary.count})"
            for name, summary in result.aggregate.judged.items()
        )
    return "\n".join(lines)

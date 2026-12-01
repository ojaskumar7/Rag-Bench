"""Render counts and failing checks for a robustness suite."""

from ragbench.robustness.experiment import RobustnessRunResult


def render_robustness(result: RobustnessRunResult) -> str:
    counts = result.summary.overall
    lines = [
        f"Experiment {result.metadata.config.experiment.name!r}",
        f"Dataset {result.metadata.dataset_name!r} (version {result.metadata.dataset_version})",
        "Robustness checks",
        f"{counts.passed} passed, {counts.failed} failed, {counts.errors} errors",
    ]
    for category, summary in result.summary.by_category.items():
        lines.append(
            f"  {category}: {summary.passed} passed, {summary.failed} failed, {summary.errors} errors"
        )
    for query_id, case in result.per_query.items():
        if case.status == "pass":
            continue
        lines.append(f"{query_id!r} [{case.status}]")
        if case.error is not None:
            lines.append(f"  {case.error}")
        lines.extend(
            f"  {check.name}: {check.detail}"
            for check in case.checks
            if not check.passed
        )
    return "\n".join(lines)

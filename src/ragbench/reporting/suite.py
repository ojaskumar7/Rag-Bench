"""Render a unified suite without blending its evaluator scores."""

from html import escape

from ragbench.reporting.render import render_evaluator
from ragbench.suite.models import EvaluatorResult, SuiteRunResult


def render_suite(result: SuiteRunResult) -> str:
    name = result.metadata.config.experiment.name
    status = "passed" if result.passed else "failed"
    sections = [f"Unified suite {name!r} ({status})"]
    for kind, item in result.evaluators.items():
        sections.append(
            f"{kind} ({'passed' if item.passed else 'failed'})\n{_details(item)}"
        )
    return "\n\n".join(sections)


def render_suite_html(result: SuiteRunResult) -> str:
    name = escape(result.metadata.config.experiment.name)
    status = "Passed" if result.passed else "Failed"
    sections = []
    for kind, item in result.evaluators.items():
        outcome = "passed" if item.passed else "failed"
        sections.append(
            f"<section><h2>{kind.title()} · {outcome}</h2>"
            f"<pre>{escape(_details(item))}</pre></section>"
        )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{name} · RAGBench</title>"
        "<style>body{font:1rem/1.5 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;"
        "max-width:64rem;color:#1d2630;background:#f7f8fb}section{border-top:1px solid #c9d0dc;"
        "margin-top:1.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;"
        "padding:1rem;border:1px solid #dde1e8}a{color:#154780}</style>"
        f"<main><h1>{name}</h1><p>Suite {status.lower()}</p>"
        '<p><a href="report.json">Full JSON report</a></p>'
        f"{''.join(sections)}</main></html>\n"
    )


def _details(item: EvaluatorResult) -> str:
    lines = []
    if item.result is not None:
        lines.append(render_evaluator(item.result))
    if item.error is not None:
        lines.append(item.error)
    for check in item.checks:
        status = "pass" if check.passed else "fail"
        previous = f", baseline={check.baseline}" if check.baseline is not None else ""
        lines.append(
            f"  [{status}] {check.path} (value={check.value}{previous}): {check.detail}"
        )
    return "\n".join(lines)

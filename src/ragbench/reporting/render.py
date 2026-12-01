"""Render individual evaluator summaries."""

from ragbench.evaluation.configured import EvaluatorRun
from ragbench.generation.experiment import GenerationRunResult
from ragbench.performance.experiment import PerformanceRunResult
from ragbench.reporting.generation import render_generation
from ragbench.reporting.performance import render_performance
from ragbench.reporting.robustness import render_robustness
from ragbench.reporting.terminal import render_terminal
from ragbench.robustness.experiment import RobustnessRunResult


def render_evaluator(result: EvaluatorRun) -> str:
    if isinstance(result, GenerationRunResult):
        return render_generation(result)
    if isinstance(result, PerformanceRunResult):
        return render_performance(result)
    if isinstance(result, RobustnessRunResult):
        return render_robustness(result)
    return render_terminal(result)

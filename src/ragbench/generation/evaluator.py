"""Evaluate generated answers and report deterministic and judged scores separately."""

from collections import defaultdict
from statistics import mean
from unicodedata import normalize

from pydantic import BaseModel

from ragbench.core.exceptions import GenerationError
from ragbench.generation.interfaces import BaseGenerationJudge, BaseGenerator
from ragbench.generation.models import (
    Answer,
    GenerationDataset,
    GenerationSample,
    JudgeAssessment,
    JudgeSettings,
)


class GenerationExampleResult(BaseModel):
    output: Answer
    deterministic: dict[str, float]
    judged: JudgeAssessment | None = None


class MetricSummary(BaseModel):
    mean: float
    count: int


class GenerationAggregate(BaseModel):
    deterministic: dict[str, MetricSummary]
    judged: dict[str, MetricSummary]


class GenerationEvaluation(BaseModel):
    per_query: dict[str, GenerationExampleResult]
    aggregate: GenerationAggregate
    judge_settings: JudgeSettings | None = None


def evaluate_generation(
    dataset: GenerationDataset,
    generator: BaseGenerator,
    *,
    judge: BaseGenerationJudge | None = None,
    judge_settings: JudgeSettings | None = None,
) -> GenerationEvaluation:
    if (judge is None) != (judge_settings is None):
        raise ValueError("judge and judge_settings must be supplied together")

    per_query: dict[str, GenerationExampleResult] = {}
    deterministic: dict[str, list[float]] = defaultdict(list)
    judged: dict[str, list[float]] = defaultdict(list)
    for sample in dataset.queries:
        try:
            output = generator.generate(sample.query)
            if not isinstance(output, Answer):
                raise TypeError("generator must return an Answer")
            output = Answer.model_validate(output)
        except Exception as error:
            raise GenerationError(
                f"generator failed for query {sample.query_id!r}: {type(error).__name__}: {error}"
            ) from error

        deterministic_scores = _deterministic_scores(sample, output)
        for name, score in deterministic_scores.items():
            deterministic[name].append(score)

        assessment = None
        if judge is not None and judge_settings is not None and not output.abstained:
            try:
                assessment = judge.judge(
                    sample.model_copy(deep=True),
                    output.model_copy(deep=True),
                    judge_settings.model_copy(),
                )
                if not isinstance(assessment, JudgeAssessment):
                    raise TypeError("judge must return a JudgeAssessment")
                assessment = JudgeAssessment.model_validate(assessment)
            except Exception as error:
                raise GenerationError(
                    f"judge failed for query {sample.query_id!r}: {type(error).__name__}: {error}"
                ) from error
            judged["correctness"].append(assessment.correctness.score)
            judged["groundedness"].append(assessment.groundedness.score)
            judged["relevance"].append(assessment.relevance.score)

        per_query[sample.query_id] = GenerationExampleResult(
            output=output, deterministic=deterministic_scores, judged=assessment
        )

    return GenerationEvaluation(
        per_query=per_query,
        aggregate=GenerationAggregate(
            deterministic=_summarize(deterministic), judged=_summarize(judged)
        ),
        judge_settings=judge_settings,
    )


def _deterministic_scores(sample: GenerationSample, output: Answer) -> dict[str, float]:
    scores = {"abstention_accuracy": float(output.abstained == (not sample.answerable))}
    if sample.answerable:
        scores["exact_match"] = float(
            not output.abstained
            and any(
                _normalize(output.answer) == _normalize(reference)
                for reference in sample.reference_answers
            )
        )
    if not output.abstained:
        citations = set(output.citations)
        scores["citation_presence"] = float(bool(citations))
        if citations:
            context_ids = {source.doc_id for source in output.context}
            scores["citation_validity"] = len(citations & context_ids) / len(citations)
    return scores


def _normalize(text: str) -> str:
    return " ".join(normalize("NFC", text).casefold().split())


def _summarize(scores: dict[str, list[float]]) -> dict[str, MetricSummary]:
    return {
        name: MetricSummary(mean=mean(values), count=len(values))
        for name, values in scores.items()
    }

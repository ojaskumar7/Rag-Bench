"""Run labeled robustness cases and report behavioral outcomes."""

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from ragbench.generation.models import normalize_answer
from ragbench.robustness.models import (
    RetrievalFixture,
    RobustnessAnswer,
    RobustnessCase,
    RobustnessSuite,
)

Status = Literal["pass", "fail", "error"]


class BaseRobustnessAdapter(ABC):
    @abstractmethod
    def respond(self, query: str, retrieval: RetrievalFixture) -> RobustnessAnswer:
        """Respond to query and simulated retrieval without access to expected behavior."""


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str


class CaseResult(BaseModel):
    case: RobustnessCase
    status: Status
    output: RobustnessAnswer | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    error: str | None = None


class CaseCounts(BaseModel):
    passed: int
    failed: int
    errors: int


class RobustnessSummary(BaseModel):
    overall: CaseCounts
    by_category: dict[str, CaseCounts]
    by_tag: dict[str, CaseCounts]


class RobustnessEvaluation(BaseModel):
    per_query: dict[str, CaseResult]
    summary: RobustnessSummary


def evaluate_robustness(
    suite: RobustnessSuite, adapter: BaseRobustnessAdapter
) -> RobustnessEvaluation:
    """Execute each case once, then check all outputs and cited sources."""
    outputs: dict[str, RobustnessAnswer] = {}
    errors: dict[str, str] = {}
    for case in suite.queries:
        try:
            response = adapter.respond(case.query, case.retrieval.model_copy(deep=True))
            if not isinstance(response, RobustnessAnswer):
                raise TypeError("adapter must return a RobustnessAnswer")
            outputs[case.query_id] = RobustnessAnswer.model_validate(
                response
            ).model_copy(deep=True)
        except Exception as error:
            errors[case.query_id] = f"{type(error).__name__}: {error}"

    per_query: dict[str, CaseResult] = {}
    overall: Counter[Status] = Counter()
    categories: dict[str, Counter[Status]] = defaultdict(Counter)
    tags: dict[str, Counter[Status]] = defaultdict(Counter)
    for case in suite.queries:
        query_id = case.query_id
        if query_id in errors:
            result = CaseResult(case=case, status="error", error=errors[query_id])
        else:
            output = outputs[query_id]
            checks = _check_response(case, output, outputs)
            result = CaseResult(
                case=case,
                status="pass" if all(item.passed for item in checks) else "fail",
                output=output,
                checks=checks,
            )
        per_query[query_id] = result
        overall[result.status] += 1
        categories[case.category][result.status] += 1
        for tag in dict.fromkeys(case.tags):
            tags[tag][result.status] += 1

    return RobustnessEvaluation(
        per_query=per_query,
        summary=RobustnessSummary(
            overall=_count(overall),
            by_category={
                category: _count(counts) for category, counts in categories.items()
            },
            by_tag={tag: _count(counts) for tag, counts in tags.items()},
        ),
    )


def _check_response(
    case: RobustnessCase, output: RobustnessAnswer, outputs: dict[str, RobustnessAnswer]
) -> list[CheckResult]:
    expected = case.expected
    checks = [
        CheckResult(
            name="behavior",
            passed=output.behavior == expected.behavior,
            detail=f"expected {expected.behavior}, observed {output.behavior}",
        )
    ]
    answer = normalize_answer(output.answer)
    if expected.acceptable_answers:
        allowed = {normalize_answer(item) for item in expected.acceptable_answers}
        checks.append(
            CheckResult(
                name="acceptable_answer",
                passed=answer in allowed,
                detail="compare normalized answer with the case's acceptable answers",
            )
        )

    citations = set(output.citations)
    unknown = citations - {source.doc_id for source in case.retrieval.sources}
    missing = set(expected.required_citations) - citations
    forbidden = set(expected.forbidden_citations) & citations
    checks.append(
        CheckResult(
            name="citation_sources",
            passed=not unknown,
            detail=f"unknown citations: {sorted(unknown)}",
        )
    )
    if expected.required_citations:
        checks.append(
            CheckResult(
                name="required_citations",
                passed=not missing,
                detail=f"missing citations: {sorted(missing)}",
            )
        )
    if expected.forbidden_citations:
        checks.append(
            CheckResult(
                name="forbidden_citations",
                passed=not forbidden,
                detail=f"forbidden citations used: {sorted(forbidden)}",
            )
        )

    if expected.same_answer_as is not None:
        reference = outputs.get(expected.same_answer_as)
        checks.append(
            CheckResult(
                name="same_answer_as",
                passed=reference is not None
                and output.behavior == reference.behavior
                and answer == normalize_answer(reference.answer),
                detail=(
                    f"compare behavior and answer with {expected.same_answer_as!r}"
                    if reference is not None
                    else f"reference case {expected.same_answer_as!r} produced no response"
                ),
            )
        )
    return checks


def _count(counts: Counter[Status]) -> CaseCounts:
    return CaseCounts(
        passed=counts["pass"], failed=counts["fail"], errors=counts["error"]
    )

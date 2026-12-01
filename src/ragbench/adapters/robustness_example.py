"""In-process fixture adapter for the packaged robustness suite."""

from ragbench.robustness import (
    BaseRobustnessAdapter,
    RetrievalFixture,
    RobustnessAnswer,
)


class ExampleRobustnessAdapter(BaseRobustnessAdapter):
    def respond(self, query: str, retrieval: RetrievalFixture) -> RobustnessAnswer:
        if query == "When does it close?":
            return RobustnessAnswer(
                answer="Which place are you asking about?", clarification_requested=True
            )
        sources = sorted(
            retrieval.sources,
            key=lambda source: not source.doc_id.startswith("current-"),
        )
        for source in sources:
            for line in (source.text or "").splitlines():
                if line.startswith("Fact: "):
                    return RobustnessAnswer(
                        answer=line.removeprefix("Fact: "),
                        citations=[source.doc_id],
                        context=[source],
                    )
        return RobustnessAnswer(
            answer="The supplied sources do not answer this.", abstained=True
        )

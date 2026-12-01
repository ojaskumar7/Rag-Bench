"""Deterministic answer fixtures for the sample generation dataset."""

from ragbench.generation import Answer, BaseGenerator, ContextSource


class ExampleGenerator(BaseGenerator):
    def generate(self, query: str) -> Answer:
        if query == "What does RAG stand for?":
            return Answer(
                answer="  Retrieval-augmented generation  ",
                context=[
                    ContextSource(
                        doc_id="glossary",
                        text="RAG means retrieval-augmented generation.",
                    )
                ],
                citations=["glossary"],
                usage={"output_tokens": 4},
            )
        if query == "Which component finds source documents?":
            return Answer(
                answer="The generator",
                context=[
                    ContextSource(
                        doc_id="retrieval",
                        text="The retriever searches for relevant documents.",
                    )
                ],
                citations=["retrieval", "missing-source"],
            )
        return Answer(answer="The available sources do not say.", abstained=True)

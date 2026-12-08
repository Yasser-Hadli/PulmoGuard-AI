from __future__ import annotations

from ..llm import GroundedAnswerGenerator
from ..schemas import RetrievedPassage


class AnswerAgent:
    """Grounded synthesis agent. It never searches and only sees selected evidence."""

    name = "answer_agent"

    def __init__(self, generator: GroundedAnswerGenerator):
        self.generator = generator

    def run(self, question: str, passages: list[RetrievedPassage]) -> str:
        return self.generator.answer(question, passages)

    def stream(self, question: str, passages: list[RetrievedPassage]):
        yield from self.generator.stream_answer(question, passages)

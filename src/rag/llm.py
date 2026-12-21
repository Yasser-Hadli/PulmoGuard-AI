from __future__ import annotations

import json
from functools import cache
from pathlib import Path
import httpx

from .schemas import RetrievedPassage


@cache
def documentary_prompt() -> str:
    path = Path(__file__).resolve().parents[2] / "prompts/agentic/documentary_answer.md"
    return path.read_text(encoding="utf-8")


class GroundedAnswerGenerator:
    def __init__(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def _request_body(self, question: str, passages: list[RetrievedPassage], stream: bool) -> dict:
        context = "\n\n".join(
            f"[S{i}] {p.title}, page {p.page}, section {p.section}\n{p.text}"
            for i, p in enumerate(passages, start=1)
        )
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": documentary_prompt()},
                {"role": "user", "content": f"Question: {question}\n\nSources:\n{context}"},
            ],
            "stream": stream,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0.1, "num_predict": 320},
        }

    def answer(self, question: str, passages: list[RetrievedPassage]) -> str:
        response = httpx.post(
            f"{self.ollama_url}/api/chat",
            json=self._request_body(question, passages, stream=False),
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    def stream_answer(self, question: str, passages: list[RetrievedPassage]):
        with httpx.stream(
            "POST",
            f"{self.ollama_url}/api/chat",
            json=self._request_body(question, passages, stream=True),
            timeout=180,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                content = event.get("message", {}).get("content", "")
                if content:
                    yield content

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
import httpx

from .schemas import RetrievedPassage


@cache
def documentary_prompt() -> str:
    path = Path(__file__).resolve().parents[2] / "prompts/agentic/documentary_answer.md"
    return path.read_text(encoding="utf-8")


class GroundedAnswerGenerator:
    def __init__(
        self, ollama_url: str, model: str, *, timeout: float = 180, max_tokens: int = 320,
        context_tokens: int | None = None, keep_alive: str = "10m",
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.timeout = httpx.Timeout(timeout, connect=5.0)
        self.max_tokens = max_tokens
        self.context_tokens = context_tokens
        self.keep_alive = keep_alive

    def _request_body(self, question: str, passages: list[RetrievedPassage], stream: bool) -> dict:
        context = "\n\n".join(
            f"[S{i}] {p.title}, page {p.page}, section {p.section}\n{p.text}"
            for i, p in enumerate(passages, start=1)
        )
        options = {"temperature": 0, "num_predict": self.max_tokens}
        if self.context_tokens is not None:
            options["num_ctx"] = self.context_tokens
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": documentary_prompt()},
                {"role": "user", "content": (
                    f"Sources BTS :\n{context}\n\nQuestion à traiter : {question}\n"
                    "Réponds directement en français et cite la source de la réponse."
                )},
            ],
            "stream": stream,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }

    def answer(self, question: str, passages: list[RetrievedPassage]) -> str:
        response = httpx.post(
            f"{self.ollama_url}/api/chat",
            json=self._request_body(question, passages, stream=False),
            timeout=self.timeout,
        )
        response.raise_for_status()
        result = response.json()
        answer = result["message"]["content"].strip()
        if result.get("done_reason") == "length":
            citations = list(re.finditer(r"\[S\d+\](?:[ \t]*\[S\d+\])*(?:[.!?])?", answer))
            return answer[:citations[-1].end()].rstrip() if citations else ""
        return answer

    def stream_answer(self, question: str, passages: list[RetrievedPassage]):
        with httpx.stream(
            "POST",
            f"{self.ollama_url}/api/chat",
            json=self._request_body(question, passages, stream=True),
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                content = event.get("message", {}).get("content", "")
                if content:
                    yield content

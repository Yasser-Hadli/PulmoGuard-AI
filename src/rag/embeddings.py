from __future__ import annotations

import httpx


class OllamaEmbeddings:
    def __init__(self, base_url: str, model: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                response = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch, "truncate": True},
                )
                response.raise_for_status()
                vectors.extend(response.json()["embeddings"])
        return vectors

    def dimension(self) -> int:
        return len(self.embed(["dimension probe"])[0])

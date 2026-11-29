from __future__ import annotations

from typing import Any

import httpx


class JinaReranker:
    def __init__(self, mode: str, model_name: str, api_key: str = ""):
        self.mode = mode
        self.model_name = model_name
        self.api_key = api_key
        self._model: Any = None

    def _local_model(self) -> Any:
        if self._model is None:
            from transformers import AutoModelForSequenceClassification

            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype="auto",
                use_flash_attn=False,
            )
            self._model.eval()
        return self._model

    def scores(self, query: str, documents: list[str]) -> list[float]:
        if self.mode == "none" or not documents:
            return [0.0] * len(documents)
        if self.mode == "jina_api" and self.api_key:
            response = httpx.post(
                "https://api.jina.ai/v1/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model_name, "query": query, "documents": documents, "top_n": len(documents)},
                timeout=120,
            )
            response.raise_for_status()
            score_by_index = {item["index"]: float(item["relevance_score"]) for item in response.json()["results"]}
            return [score_by_index[i] for i in range(len(documents))]
        model = self._local_model()
        # Chunks target ~220 words; 384 tokens retain their useful clinical content
        # while cutting the CPU cross-encoder cost compared with 512 tokens.
        raw = model.compute_score([[query, doc] for doc in documents], max_length=384)
        if isinstance(raw, (int, float)):
            return [float(raw)]
        return [float(value) for value in raw]

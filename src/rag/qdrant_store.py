from __future__ import annotations

import time
import uuid
from typing import Any

import httpx


class QdrantStore:
    def __init__(self, base_url: str, collection: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.collection = collection
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.request(method, f"{self.base_url}{path}", **kwargs)
            if response.is_error:
                raise RuntimeError(f"Qdrant {method} {path} returned {response.status_code}: {response.text}")
            return response.json()

    def wait_ready(self, attempts: int = 30) -> None:
        for _ in range(attempts):
            try:
                self._request("GET", "/collections")
                return
            except Exception:
                time.sleep(1)
        raise RuntimeError("Qdrant is not reachable")

    def recreate_collection(self, vector_size: int) -> None:
        try:
            self._request("DELETE", f"/collections/{self.collection}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
        self._request(
            "PUT",
            f"/collections/{self.collection}",
            json={"vectors": {"dense": {"size": vector_size, "distance": "Cosine"}}},
        )
        self._request(
            "PUT",
            f"/collections/{self.collection}/index?wait=true",
            json={"field_name": "text", "field_schema": {"type": "text", "scoring": True}},
        )
        self._request(
            "PUT",
            f"/collections/{self.collection}/index?wait=true",
            json={"field_name": "doc_id", "field_schema": "keyword"},
        )

    def upsert(self, chunks: list[dict[str, Any]], vectors: list[list[float]], batch_size: int = 64) -> None:
        points = [
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])),
                "vector": {"dense": vector},
                "payload": chunk,
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), batch_size):
            self._request(
                "PUT",
                f"/collections/{self.collection}/points?wait=true",
                json={"points": points[start : start + batch_size]},
            )

    def info(self) -> dict[str, Any]:
        return self._request("GET", f"/collections/{self.collection}")["result"]

    def _query(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        result = self._request("POST", f"/collections/{self.collection}/points/query", json=body)["result"]
        return result.get("points", result) if isinstance(result, dict) else result

    def search(
        self, query: str, vector: list[float], mode: str, limit: int, doc_id: str | None = None,
    ) -> list[dict[str, Any]]:
        common = {"limit": limit, "with_payload": True, "with_vector": True}
        filters = {"filter": {"must": [{"key": "doc_id", "match": {"value": doc_id}}]}} if doc_id else {}
        if mode == "dense":
            body = {**common, "query": vector, "using": "dense"}
        elif mode == "bm25":
            body = {**common, "query": {"text": query}, "using": "text"}
        else:
            body = {
                **common,
                "prefetch": [
                    {"query": vector, "using": "dense", "limit": limit, **filters},
                    {"query": {"text": query}, "using": "text", "limit": limit, **filters},
                ],
                "query": {"fusion": "rrf"},
            }
        return self._query({**body, **filters})

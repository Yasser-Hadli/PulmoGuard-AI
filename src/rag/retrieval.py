from __future__ import annotations

import math
from time import perf_counter
from typing import Any

import numpy as np

from .embeddings import OllamaEmbeddings
from .evidence import clinical_candidates, evidence_query
from .qdrant_store import QdrantStore
from .reranker import JinaReranker
from .schemas import RetrievedPassage


def _cosine(a: list[float], b: list[float]) -> float:
    av, bv = np.asarray(a), np.asarray(b)
    denominator = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denominator) if denominator else 0.0


def mmr(passages: list[RetrievedPassage], top_k: int, lambda_mult: float) -> list[RetrievedPassage]:
    if len(passages) <= top_k:
        return passages
    relevance = [p.rerank_score if p.rerank_score is not None else p.score for p in passages]
    low, high = min(relevance), max(relevance)
    normalized = [(x - low) / (high - low) if high > low else 1.0 for x in relevance]
    selected: list[int] = []
    remaining = list(range(len(passages)))
    while remaining and len(selected) < top_k:
        if not selected:
            best = max(remaining, key=lambda i: normalized[i])
        else:
            def score(i: int) -> float:
                vector = passages[i].vector or []
                redundancy = max(_cosine(vector, passages[j].vector or []) for j in selected) if vector else 0.0
                return lambda_mult * normalized[i] - (1 - lambda_mult) * redundancy
            best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)
    return [passages[i] for i in selected]


class Retriever:
    def __init__(self, store: QdrantStore, embedder: OllamaEmbeddings, reranker: JinaReranker, mmr_lambda: float):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.mmr_lambda = mmr_lambda

    def search(
        self, query: str, mode: str, candidate_k: int, top_k: int,
        use_reranker: bool, use_mmr: bool, with_trace: bool = False, doc_id: str | None = None,
        *, clinical_evidence: bool = False,
    ):
        started = perf_counter()
        retrieval_query = evidence_query(query) if clinical_evidence else query
        embedding_started = perf_counter()
        vector = self.embedder.embed([retrieval_query])[0] if mode != "bm25" else []
        embedding_ms = (perf_counter() - embedding_started) * 1000
        search_started = perf_counter()
        points = self.store.search(retrieval_query, vector, mode, candidate_k, doc_id=doc_id)
        qdrant_ms = (perf_counter() - search_started) * 1000
        passages = []
        for point in points:
            payload = point.get("payload") or {}
            dense_vector = point.get("vector", {}).get("dense") if isinstance(point.get("vector"), dict) else point.get("vector")
            passages.append(RetrievedPassage(
                id=str(point["id"]), text=payload.get("text", ""), doc_id=payload.get("doc_id", ""),
                title=payload.get("title", ""), page=int(payload.get("page", 0)), section=payload.get("section", ""),
                source_url=payload.get("source_url", ""), score=float(point.get("score", 0.0)), vector=dense_vector,
                metadata={k: v for k, v in payload.items() if k != "text"},
            ))
        rerank_started = perf_counter()
        if use_reranker and passages:
            scores = self.reranker.scores(query, [p.text for p in passages])
            for passage, score in zip(passages, scores, strict=True):
                section = passage.section.lower()
                lower_text = passage.text.lower()
                penalty = 1.0
                if "reference" in section:
                    penalty = 0.20
                elif any(marker in lower_text for marker in ("gradeprofiler", "meta-bias assessment", "guideline process handbook")):
                    penalty = 0.25
                passage.metadata["jina_raw_score"] = score
                passage.metadata["quality_penalty"] = penalty
                passage.rerank_score = score * penalty
            passages.sort(key=lambda p: p.rerank_score if p.rerank_score is not None else -math.inf, reverse=True)
        reranker_ms = (perf_counter() - rerank_started) * 1000
        mmr_started = perf_counter()
        if clinical_evidence:
            passages = clinical_candidates(query, passages)
        if use_mmr:
            passages = mmr(passages, top_k, self.mmr_lambda)
        else:
            passages = passages[:top_k]
        mmr_ms = (perf_counter() - mmr_started) * 1000
        trace = {
            "embedding": round(embedding_ms, 2),
            "qdrant_search": round(qdrant_ms, 2),
            "jina_reranker": round(reranker_ms, 2),
            "mmr": round(mmr_ms, 2),
            "rag_tool_total": round((perf_counter() - started) * 1000, 2),
        }
        return (passages, trace) if with_trace else passages

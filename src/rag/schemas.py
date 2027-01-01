from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


SearchMode = Literal["dense", "bm25", "hybrid"]


class QueryUnderstanding(BaseModel):
    original_query: str
    normalized_query: str
    intent: str = "clinical_information"
    entities: dict[str, list[str]] = Field(default_factory=dict)
    reformulations: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    used_llm: bool = False


class SearchRequest(BaseModel):
    question: str = Field(min_length=3)
    mode: SearchMode = "hybrid"
    candidate_k: int = Field(default=10, ge=3, le=100)
    top_k: int = Field(default=4, ge=1, le=20)
    use_query_intelligence: bool = True
    use_reranker: bool = True
    use_mmr: bool = True
    clinical_evidence: bool = False


class AskRequest(SearchRequest):
    generate_answer: bool = True


class IngestRequest(BaseModel):
    force: bool = False
    extractor: Literal["docling", "pypdf"] = "docling"


class RetrievedPassage(BaseModel):
    id: str
    text: str
    doc_id: str
    title: str
    page: int
    section: str = ""
    source_url: str = ""
    score: float = 0.0
    rerank_score: float | None = None
    vector: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

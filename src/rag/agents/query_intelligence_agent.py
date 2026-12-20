from __future__ import annotations

from pydantic import BaseModel

from ..query_intelligence import QueryIntelligence
from ..schemas import QueryUnderstanding, SearchMode


class QueryPlan(BaseModel):
    """Typed contract produced by the root agent and consumed by tools."""

    understanding: QueryUnderstanding
    retrieval_query: str
    route: str = "rag_search"
    retrieval_mode: SearchMode = "hybrid"
    strategy: str
    needs_rag: bool = True
    doc_id: str | None = None


class QueryIntelligenceAgent:
    """Root routing agent with a deterministic fast path and conditional LLM fallback."""

    name = "query_intelligence_agent"

    def __init__(self, intelligence: QueryIntelligence):
        self.intelligence = intelligence

    def plan(self, question: str, mode: SearchMode, allow_llm: bool = True) -> QueryPlan:
        understanding = self.intelligence.analyze(question, use_llm=allow_llm)
        return QueryPlan(
            understanding=understanding,
            retrieval_query=understanding.normalized_query,
            retrieval_mode=mode,
            strategy="llm_fallback" if understanding.used_llm else "fast_path",
        )

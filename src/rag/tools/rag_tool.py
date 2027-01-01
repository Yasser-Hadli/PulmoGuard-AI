from __future__ import annotations

from typing import Any

from ..agents.query_intelligence_agent import QueryPlan
from ..retrieval import Retriever
from ..schemas import RetrievedPassage, SearchRequest


class RAGSearchTool:
    """Stateless evidence retrieval tool callable by an orchestrator or another agent."""

    name = "rag_search"
    description = "Search the indexed BTS 2023 pneumothorax corpus and return cited evidence passages."

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    @classmethod
    def definition(cls) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": cls.name,
                "description": cls.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "mode": {"type": "string", "enum": ["dense", "bm25", "hybrid"]},
                        "candidate_k": {"type": "integer", "minimum": 3, "maximum": 50},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 12},
                    },
                    "required": ["query"],
                },
            },
        }

    def run(self, plan: QueryPlan, request: SearchRequest) -> tuple[list[RetrievedPassage], dict[str, float]]:
        return self.retriever.search(
            plan.retrieval_query,
            plan.retrieval_mode,
            request.candidate_k,
            request.top_k,
            request.use_reranker,
            request.use_mmr,
            with_trace=True,
            doc_id=plan.doc_id,
            clinical_evidence=request.clinical_evidence,
        )

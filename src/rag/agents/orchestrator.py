from __future__ import annotations

import json
from time import perf_counter
from typing import Any

from ..schemas import AskRequest, SearchRequest
from ..tools.rag_tool import RAGSearchTool
from .answer_agent import AnswerAgent
from .query_intelligence_agent import QueryIntelligenceAgent


class AgenticRAGOrchestrator:
    """Low-latency state machine coordinating agents and tools with bounded work."""

    name = "pulmoguard_orchestrator"

    def __init__(self, query_agent: QueryIntelligenceAgent, rag_tool: RAGSearchTool, answer_agent: AnswerAgent):
        self.query_agent = query_agent
        self.rag_tool = rag_tool
        self.answer_agent = answer_agent

    def search(self, request: SearchRequest) -> dict[str, Any]:
        started = perf_counter()
        query_started = perf_counter()
        plan = self.query_agent.plan(request.question, request.mode, request.use_query_intelligence)
        query_ms = (perf_counter() - query_started) * 1000

        passages, retrieval_trace = self.rag_tool.run(plan, request)
        total_ms = (perf_counter() - started) * 1000
        return {
            "query": plan.understanding.model_dump(),
            "mode": request.mode,
            "agent_trace": {
                "orchestrator": self.name,
                "root_agent": self.query_agent.name,
                "query_strategy": plan.strategy,
                "tool": self.rag_tool.name,
                "answer_agent": self.answer_agent.name,
                "route": plan.route,
            },
            "timings_ms": {"query_intelligence": round(query_ms, 2), **retrieval_trace, "search_total": round(total_ms, 2)},
            "stages": {
                "dense": request.mode in {"dense", "hybrid"},
                "bm25": request.mode in {"bm25", "hybrid"},
                "rrf": request.mode == "hybrid",
                "hybrid_execution": "qdrant_prefetch_parallel" if request.mode == "hybrid" else "single_branch",
                "jina_reranker": request.use_reranker,
                "mmr": request.use_mmr,
            },
            "passages": [p.model_dump(exclude={"vector"}) for p in passages],
            "_passage_objects": passages,
        }

    def ask(self, request: AskRequest) -> dict[str, Any]:
        started = perf_counter()
        result = self.search(request)
        objects = result.pop("_passage_objects")
        answer_started = perf_counter()
        result["answer"] = self.answer_agent.run(request.question, objects) if request.generate_answer else None
        result["timings_ms"]["answer_generation"] = round((perf_counter() - answer_started) * 1000, 2)
        result["timings_ms"]["total"] = round((perf_counter() - started) * 1000, 2)
        return result

    def ask_stream(self, request: AskRequest):
        started = perf_counter()
        result = self.search(request)
        objects = result.pop("_passage_objects")
        yield json.dumps({"type": "context", "data": result}, ensure_ascii=False) + "\n"
        generation_started = perf_counter()
        for token in self.answer_agent.stream(request.question, objects):
            yield json.dumps({"type": "token", "content": token}, ensure_ascii=False) + "\n"
        timings = {
            "answer_generation": round((perf_counter() - generation_started) * 1000, 2),
            "total": round((perf_counter() - started) * 1000, 2),
        }
        yield json.dumps({"type": "done", "timings_ms": timings}, ensure_ascii=False) + "\n"

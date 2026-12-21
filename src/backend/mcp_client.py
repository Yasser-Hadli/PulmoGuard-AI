"""Optional adapter used by the existing documentary LangGraph."""
import asyncio
import os
import sys
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.rag.schemas import RetrievedPassage


async def call_document_tool(name: str, args: dict) -> dict:
    server = StdioServerParameters(command=sys.executable, args=["-m", "src.backend.mcp_server"], env=dict(os.environ))
    async with stdio_client(server) as (source, sink):
        async with ClientSession(source, sink, read_timeout_seconds=timedelta(seconds=40)) as session:
            await session.initialize()
            response = await session.call_tool(name, args)
            if response.isError or not response.structuredContent:
                raise RuntimeError("Outil MCP documentaire indisponible")
            return response.structuredContent


def call(name: str, args: dict) -> dict:
    try:
        return asyncio.run(call_document_tool(name, args))
    except Exception as exc:
        raise RuntimeError("Serveur MCP documentaire indisponible") from exc


class RemoteRAGTool:
    def run(self, plan, request):
        response = call("rag_search", {
            "query": plan.retrieval_query, "mode": plan.retrieval_mode, "doc_id": plan.doc_id,
            "candidate_k": request.candidate_k, "top_k": request.top_k,
            "use_reranker": request.use_reranker, "use_mmr": request.use_mmr,
        })
        return [RetrievedPassage.model_validate(item) for item in response["passages"]], response["timings_ms"]


def read_page(doc_id: str, page: int) -> list[RetrievedPassage]:
    response = call("read_document_page", {"doc_id": doc_id, "page": page})
    return [RetrievedPassage.model_validate(item) for item in response["passages"]]

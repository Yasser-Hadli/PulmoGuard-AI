"""Optional adapter used by the existing documentary LangGraph."""
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.rag.schemas import RetrievedPassage

LOGGER = logging.getLogger(__name__)


class DocumentToolClient:
    """Own one stdio connection on the backend event loop."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.ready: asyncio.Future[ClientSession] | None = None
        self.disconnect = asyncio.Event()
        self.connection: asyncio.Task | None = None

    async def _serve(self, ready: asyncio.Future[ClientSession], disconnect: asyncio.Event) -> None:
        server = StdioServerParameters(
            command=sys.executable, args=["-m", "src.backend.mcp_server"], env=dict(os.environ),
        )
        try:
            async with stdio_client(server) as (source, sink):
                async with ClientSession(source, sink, read_timeout_seconds=timedelta(seconds=14)) as session:
                    await session.initialize()
                    ready.set_result(session)
                    await disconnect.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                LOGGER.info("Connexion MCP documentaire terminée (%s)", type(exc).__name__)
        finally:
            if not ready.done():
                ready.cancel()

    async def request(self, name: str, args: dict) -> dict:
        if self.connection is not None and self.disconnect.is_set():
            await asyncio.shield(self.connection)
        if self.connection is None or self.connection.done():
            self.ready = self.loop.create_future()
            self.disconnect = asyncio.Event()
            self.connection = asyncio.create_task(self._serve(self.ready, self.disconnect))

        disconnect = self.disconnect
        session = await asyncio.shield(self.ready)
        try:
            response = await session.call_tool(name, args)
        except Exception:
            disconnect.set()
            raise
        if response.isError or not response.structuredContent:
            raise RuntimeError("Outil MCP documentaire indisponible")
        return response.structuredContent

    async def close(self) -> None:
        self.disconnect.set()
        if self.connection is None:
            return
        if not self.ready.done():
            self.connection.cancel()
        await asyncio.gather(self.connection, return_exceptions=True)


_client: DocumentToolClient | None = None


@asynccontextmanager
async def document_tool_session():
    global _client
    client = DocumentToolClient()
    _client = client
    try:
        yield
    finally:
        _client = None
        await client.close()


async def call_document_tool(name: str, args: dict) -> dict:
    client = DocumentToolClient()
    try:
        return await client.request(name, args)
    finally:
        await client.close()


def call(name: str, args: dict) -> dict:
    try:
        client = _client
        if client is None:
            return asyncio.run(call_document_tool(name, args))
        pending = asyncio.run_coroutine_threadsafe(client.request(name, args), client.loop)
        try:
            return pending.result(timeout=19)
        except TimeoutError:
            pending.cancel()
            raise
    except Exception as exc:
        raise RuntimeError("Serveur MCP documentaire indisponible") from exc


class RemoteRAGTool:
    def run(self, plan, request):
        response = call("rag_search", {
            "query": plan.retrieval_query, "mode": plan.retrieval_mode, "doc_id": plan.doc_id,
            "candidate_k": request.candidate_k, "top_k": request.top_k,
            "use_reranker": request.use_reranker, "use_mmr": request.use_mmr,
            "clinical_evidence": request.clinical_evidence,
        })
        return [RetrievedPassage.model_validate(item) for item in response["passages"]], response["timings_ms"]


def read_page(doc_id: str, page: int) -> list[RetrievedPassage]:
    response = call("read_document_page", {"doc_id": doc_id, "page": page})
    return [RetrievedPassage.model_validate(item) for item in response["passages"]]

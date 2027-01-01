import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from src.backend import mcp_client


def test_document_tool_reuses_session_and_recovers_after_disconnect(monkeypatch):
    events = []

    @asynccontextmanager
    async def transport(_):
        events.append("open")
        try:
            yield None, None
        finally:
            events.append("close")

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            self.owner = asyncio.current_task()
            return self

        async def __aexit__(self, *args):
            assert self.owner == asyncio.current_task()

        async def initialize(self):
            events.append("initialize")

        async def call_tool(self, name, args):
            if name == "disconnected":
                raise OSError("Transport disconnected")
            return SimpleNamespace(isError=False, structuredContent=args)

    monkeypatch.setattr(mcp_client, "stdio_client", transport)
    monkeypatch.setattr(mcp_client, "ClientSession", Session)

    async def run():
        async with mcp_client.document_tool_session():
            first, second = await asyncio.gather(
                asyncio.to_thread(mcp_client.call, "rag_search", {"query": "pneumothorax"}),
                asyncio.to_thread(mcp_client.call, "read_document_page", {"page": 1}),
            )
            assert first == {"query": "pneumothorax"}
            assert second == {"page": 1}
            assert events == ["open", "initialize"]

            with pytest.raises(RuntimeError, match="Serveur MCP"):
                await asyncio.to_thread(mcp_client.call, "disconnected", {})
            assert await asyncio.to_thread(mcp_client.call, "read_document_page", {"page": 2}) == {"page": 2}

        assert events == ["open", "initialize", "close", "open", "initialize", "close"]

    asyncio.run(run())

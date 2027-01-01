"""Read-only BTS tools served over MCP stdio."""
import json
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from src.rag.agents.query_intelligence_agent import QueryPlan
from src.rag.document_graph import read_extracted_page, serialize
from src.rag.schemas import QueryUnderstanding, SearchMode, SearchRequest

from .assistant import rag_pipeline

server = FastMCP("pulmoguard-documentary")


class PassageResult(BaseModel):
    passages: list[dict]
    timings_ms: dict[str, float] = Field(default_factory=dict)


def validate_document(doc_id: str) -> None:
    file = rag_pipeline().settings.metadata_file
    if not any(doc["doc_id"] == doc_id for doc in json.loads(file.read_text(encoding="utf-8"))):
        raise ValueError("Document BTS inconnu")


@server.tool()
def rag_search(
    query: Annotated[str, Field(min_length=3, max_length=1000)],
    mode: SearchMode = "hybrid",
    doc_id: str | None = None,
    candidate_k: Annotated[int, Field(ge=3, le=50)] = 10,
    top_k: Annotated[int, Field(ge=1, le=12)] = 4,
    use_reranker: bool = False,
    use_mmr: bool = True,
    clinical_evidence: bool = False,
) -> PassageResult:
    """Return source passages from the BTS corpus without generating an answer."""
    if top_k > candidate_k or not query.strip():
        raise ValueError("Paramètres de recherche invalides")
    if doc_id:
        validate_document(doc_id)
    plan = QueryPlan(
        understanding=QueryUnderstanding(original_query=query, normalized_query=query),
        retrieval_query=query, retrieval_mode=mode, doc_id=doc_id, strategy="mcp",
    )
    request = SearchRequest(question=query, mode=mode, candidate_k=candidate_k, top_k=top_k,
                            use_reranker=use_reranker, use_mmr=use_mmr, clinical_evidence=clinical_evidence)
    passages, timings = rag_pipeline().rag_tool.run(plan, request)
    return PassageResult(passages=[serialize(item) for item in passages], timings_ms=timings)


@server.tool()
def read_document_page(doc_id: str, page: Annotated[int, Field(ge=1)]) -> PassageResult:
    """Return the extracted text and provenance of a known BTS document page."""
    validate_document(doc_id)
    passages = read_extracted_page(rag_pipeline().settings.extracted_dir, doc_id, page)
    return PassageResult(passages=[serialize(item) for item in passages])


if __name__ == "__main__":
    server.run(transport="stdio")

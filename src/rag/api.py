import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .pipeline import RAGPipeline
from .document_graph import DocumentRequest, build_document_graph
from .schemas import AskRequest, IngestRequest, SearchRequest


app = FastAPI(title="PulmoGuard AI RAG API", version="0.1.0")
pipeline = RAGPipeline()
document_graph = build_document_graph(
    pipeline.query_agent, pipeline.rag_tool, pipeline.answer_agent,
    pipeline.settings.metadata_file, pipeline.settings.extracted_dir,
)


@app.on_event("startup")
def warm_up_models() -> None:
    """Move the one-time Jina load cost to service startup, not the first user request."""
    if pipeline.settings.reranker_mode == "jina_local":
        pipeline.reranker._local_model()


@app.get("/health")
def health() -> dict:
    return {"api": "ok", **pipeline.stats()}


@app.get("/stats")
def stats() -> dict:
    return pipeline.stats()


@app.get("/tools")
def tools() -> dict:
    return {"tools": [pipeline.rag_tool.definition()]}


@app.get("/architecture")
def architecture() -> dict:
    """Inspectable registry for the multi-agent demo and observability."""
    return {
        "orchestrator": pipeline.orchestrator.name,
        "agents": [
            {
                "name": pipeline.query_agent.name,
                "role": "root_router_and_query_intelligence",
                "fast_path": "deterministic_medical_lexicon",
                "llm_fallback": pipeline.settings.llm_model,
                "fallback_condition": "confidence_below_0.80",
            },
            {
                "name": pipeline.answer_agent.name,
                "role": "grounded_cited_synthesis",
                "model": pipeline.settings.answer_model,
            },
        ],
        "tools": [pipeline.rag_tool.definition()],
        "retrieval": {
            "dense": pipeline.settings.embedding_model,
            "lexical": "Qdrant BM25",
            "fusion": "RRF",
            "hybrid_execution": "Qdrant composite prefetch",
            "reranker": pipeline.settings.jina_model,
            "candidate_k": pipeline.settings.candidate_k,
            "top_k": pipeline.settings.top_k,
            "diversification": f"MMR lambda={pipeline.settings.mmr_lambda}",
        },
    }


@app.post("/agent/query-plan")
def query_plan(request: SearchRequest) -> dict:
    return pipeline.query_agent.plan(
        request.question, request.mode, request.use_query_intelligence
    ).model_dump()


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    try:
        return pipeline.ingest(request.force, request.extractor)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/search")
def search(request: SearchRequest) -> dict:
    try:
        result = pipeline.search(request)
        result.pop("_passage_objects", None)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc


@app.post("/tools/rag-search")
def rag_search_tool(request: SearchRequest) -> dict:
    """Tool-compatible alias used by the agentic orchestrator and future agents."""
    return search(request)


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    try:
        return pipeline.ask(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG failed: {exc}") from exc


@app.post("/graph/ask")
def graph_ask(request: DocumentRequest) -> dict:
    try:
        state = document_graph.invoke({"request": request})
    except (httpx.HTTPError, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail="Un service du parcours documentaire est indisponible.") from exc
    return {**state["result"], "trace": state["trace"]}


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    return StreamingResponse(pipeline.ask_stream(request), media_type="application/x-ndjson")

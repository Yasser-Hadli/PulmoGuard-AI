from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chunker import chunk_corpus
from .agents import AnswerAgent, AgenticRAGOrchestrator, QueryIntelligenceAgent
from .config import Settings, get_settings
from .embeddings import OllamaEmbeddings
from .extractor import extract_corpus
from .llm import GroundedAnswerGenerator
from .qdrant_store import QdrantStore
from .query_intelligence import QueryIntelligence
from .reranker import JinaReranker
from .retrieval import Retriever
from .tools import RAGSearchTool
from .schemas import AskRequest, SearchRequest


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embedder = OllamaEmbeddings(self.settings.ollama_url, self.settings.embedding_model)
        self.store = QdrantStore(self.settings.qdrant_url, self.settings.qdrant_collection)
        self.query_intelligence = QueryIntelligence(self.settings.ollama_url, self.settings.llm_model)
        self.reranker = JinaReranker(
            self.settings.reranker_mode, self.settings.jina_model, self.settings.jina_api_key
        )
        self.retriever = Retriever(self.store, self.embedder, self.reranker, self.settings.mmr_lambda)
        self.generator = GroundedAnswerGenerator(self.settings.ollama_url, self.settings.answer_model)
        self.query_agent = QueryIntelligenceAgent(self.query_intelligence)
        self.rag_tool = RAGSearchTool(self.retriever)
        self.answer_agent = AnswerAgent(self.generator)
        self.orchestrator = AgenticRAGOrchestrator(self.query_agent, self.rag_tool, self.answer_agent)

    def ingest(self, force: bool = False, extractor: str = "docling") -> dict[str, Any]:
        chunks_file = self.settings.chunks_dir / "chunks.jsonl"
        if force or not chunks_file.exists():
            extracted = extract_corpus(
                self.settings.raw_dir, self.settings.metadata_file, self.settings.extracted_dir, extractor
            )
            chunks = chunk_corpus(
                self.settings.extracted_dir,
                chunks_file,
                self.settings.chunk_target_words,
                self.settings.chunk_overlap_words,
            )
        else:
            extracted = [json.loads(path.read_text(encoding="utf-8")) for path in self.settings.extracted_dir.glob("*.json")]
            chunks = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines() if line]

        vectors = self.embedder.embed([chunk["text"] for chunk in chunks])
        self.store.wait_ready()
        self.store.recreate_collection(len(vectors[0]))
        self.store.upsert(chunks, vectors)
        extraction_methods = {}
        for item in extracted:
            method = item["extraction"]["method"]
            extraction_methods[method] = extraction_methods.get(method, 0) + 1
        return {
            "documents": len(extracted),
            "chunks": len(chunks),
            "embedding_model": self.settings.embedding_model,
            "vector_dimension": len(vectors[0]),
            "extraction_methods": extraction_methods,
            "collection": self.settings.qdrant_collection,
        }

    def search(self, request: SearchRequest) -> dict[str, Any]:
        return self.orchestrator.search(request)

    def ask(self, request: AskRequest) -> dict[str, Any]:
        return self.orchestrator.ask(request)

    def ask_stream(self, request: AskRequest):
        yield from self.orchestrator.ask_stream(request)

    def stats(self) -> dict[str, Any]:
        try:
            info = self.store.info()
            return {
                "ready": True,
                "collection": self.settings.qdrant_collection,
                "points_count": info.get("points_count", 0),
                "indexed_vectors_count": info.get("indexed_vectors_count", 0),
                "status": info.get("status"),
            }
        except Exception as exc:
            return {"ready": False, "error": str(exc), "collection": self.settings.qdrant_collection}

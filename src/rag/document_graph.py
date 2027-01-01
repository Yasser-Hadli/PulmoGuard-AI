from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable
from pathlib import Path
from textwrap import shorten
from time import perf_counter
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
import httpx
from pydantic import Field

from .agents.answer_agent import AnswerAgent
from .agents.query_intelligence_agent import QueryIntelligenceAgent, QueryPlan
from .evidence import FOLLOW_UP
from .schemas import AskRequest, RetrievedPassage
from .tools.rag_tool import RAGSearchTool

CITATION = re.compile(r"\[S(\d+)\]")
ANNEX = re.compile(r"\b(?:annexe|appendix)\s+(A\d+)\b", re.IGNORECASE)
PAGE = re.compile(r"\bpage\s+(\d+)\b", re.IGNORECASE)
DOCUMENT_REFERENCE = re.compile(r"\b(?:ce document|ce pdf|cette annexe|ce guide)\b", re.IGNORECASE)
Status = Literal["answered", "retrieved", "clarification", "insufficient_evidence"]


class DocumentRequest(AskRequest):
    doc_id: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")
    page: int | None = Field(default=None, ge=1)


class DocumentState(TypedDict, total=False):
    request: DocumentRequest
    plan: QueryPlan
    page: int | None
    route: Literal["retrieve", "read_page", "clarify"]
    clarification: str
    passages: list[RetrievedPassage]
    selected: list[RetrievedPassage]
    retrieval_attempts: Annotated[list[dict], operator.add]
    generation_attempts: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]
    repaired: bool
    generation_timed_out: bool
    answer: str
    cited_indices: list[int]
    status: Status
    result: dict


def read_extracted_page(extracted_dir: Path, doc_id: str, page: int) -> list[RetrievedPassage]:
    path = extracted_dir / f"{doc_id}.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    metadata = document["document"]
    passages = [
        RetrievedPassage(
            id=f"{doc_id}:page:{page}", doc_id=doc_id, page=page,
            title=metadata["title"], source_url=metadata.get("source_url", ""),
            text=item["markdown"],
        )
        for item in document["pages"] if item["page"] == page
    ]
    return passages


def build_document_graph(
    planner: QueryIntelligenceAgent,
    rag: RAGSearchTool,
    answer_agent: AnswerAgent,
    metadata_file: Path,
    extracted_dir: Path,
    *,
    page_reader: Callable[[str, int], list[RetrievedPassage]] | None = None,
    return_excerpts_on_timeout: bool = False,
    retry_retrieval: bool = True,
    retry_generation: bool = True,
):
    def plan(state: DocumentState) -> DocumentState:
        request = state["request"]
        documents = json.loads(metadata_file.read_text(encoding="utf-8"))
        matches = {match.lower() for match in ANNEX.findall(request.question)}
        explicit_ids = [
            doc["doc_id"] for doc in documents
            if matches.intersection(doc["doc_id"].split("_"))
        ]
        doc_id = request.doc_id or (explicit_ids[0] if len(explicit_ids) == 1 else None)
        page_match = PAGE.search(request.question)
        page = request.page if request.page is not None else (
            int(page_match.group(1)) if page_match else None
        )
        clarification = ""
        if matches and (len(matches) != 1 or explicit_ids != [doc_id]):
            clarification = "Précise l’annexe BTS à utiliser pour cette question."
        elif doc_id and not any(doc["doc_id"] == doc_id for doc in documents):
            clarification = "Ce document ne figure pas dans le corpus BTS."
        elif doc_id is None and (page is not None or DOCUMENT_REFERENCE.search(request.question)):
            clarification = "Quel document BTS veux-tu consulter ?"
        elif page is not None and page < 1:
            clarification = "Indique un numéro de page à partir de 1."
        route = "clarify" if clarification else "read_page" if page is not None else "retrieve"
        query_plan = planner.plan(
            request.question, request.mode, request.use_query_intelligence and route == "retrieve"
        )
        return {
            "plan": query_plan.model_copy(update={
                "doc_id": doc_id,
                "route": route,
                "needs_rag": route == "retrieve",
            }),
            "route": route,
            "page": page,
            "clarification": clarification,
        }

    def retrieve(state: DocumentState) -> DocumentState:
        query_plan = state["plan"]
        passages, timing = rag.run(query_plan, state["request"])
        return {
            "passages": passages,
            "retrieval_attempts": [{
                "query": query_plan.retrieval_query,
                "doc_id": query_plan.doc_id,
                "passages": [serialize(passage) for passage in passages],
                "timings_ms": timing,
            }],
        }

    def read_page(state: DocumentState) -> DocumentState:
        doc_id = state["plan"].doc_id
        page = state["page"]
        passages = page_reader(doc_id, page) if page_reader else read_extracted_page(extracted_dir, doc_id, page)
        return {"passages": passages, "retrieval_attempts": [{
            "doc_id": doc_id, "page": page,
            "passages": [serialize(passage) for passage in passages],
        }]}

    def evidence_builder(state: DocumentState) -> DocumentState:
        selected = []
        seen = set()
        doc_id = state["plan"].doc_id
        for passage in state["passages"]:
            text = " ".join(passage.text.split()).casefold()
            if text and text not in seen and (doc_id is None or passage.doc_id == doc_id):
                if state["route"] == "retrieve" and state["request"].clinical_evidence and len(passage.text) > 1450:
                    passage = passage.model_copy(update={"text": shorten(passage.text, width=1450, placeholder="…")})
                selected.append(passage)
                seen.add(text)
        return {"selected": selected[:state["request"].top_k]}

    def evidence_repairer(state: DocumentState) -> DocumentState:
        query_plan = state["plan"]
        tried = query_plan.retrieval_query.casefold().strip()
        alternatives = [*query_plan.understanding.reformulations, state["request"].question]
        alternative = next(
            (text.strip() for text in alternatives if text.strip() and text.casefold().strip() != tried),
            query_plan.retrieval_query,
        )
        if state["selected"]:
            return {"repaired": True}
        mode = query_plan.retrieval_mode
        if state["request"].clinical_evidence:
            alternative, mode = query_plan.retrieval_query, "bm25"
        elif alternative == query_plan.retrieval_query:
            mode = "hybrid" if mode != "hybrid" else "bm25"
        return {"repaired": True, "plan": query_plan.model_copy(update={
            "retrieval_query": alternative, "retrieval_mode": mode,
        })}

    def generate(state: DocumentState) -> DocumentState:
        passages = state["selected"]
        question = state["request"].question
        if state["request"].clinical_evidence and FOLLOW_UP.search(state["plan"].retrieval_query):
            question += "\nSi les extraits prévoient un contrôle radiologique, précise pour qui et à quel délai."
        if state.get("generation_attempts"):
            question += "\nPour cette nouvelle tentative, vérifie que chaque citation [S…] existe dans les sources fournies."
        timed_out = False
        try:
            answer = answer_agent.run(question, passages)
        except httpx.TimeoutException:
            if not return_excerpts_on_timeout:
                raise
            answer, timed_out = "", True
        return {"answer": answer, "generation_timed_out": timed_out, "generation_attempts": [{
            "context": [
                {"citation": f"S{index}", **serialize(passage)}
                for index, passage in enumerate(passages, start=1)
            ],
        }]}

    def validate_citations(state: DocumentState) -> DocumentState:
        answer = state["answer"]
        if state["request"].clinical_evidence and re.search(
            r"\b(?:secondaire|secondary)\s*\(PSP\)|\b(?:primaire|primary)\s*\(SSP\)", answer, re.I,
        ):
            return {"status": "insufficient_evidence", "cited_indices": []}
        tokens = CITATION.findall(answer)
        if tokens and all(
            len(token) <= len(str(len(state["selected"])))
            and token == str(int(token))
            and 1 <= int(token) <= len(state["selected"])
            for token in tokens
        ):
            return {"status": "answered", "cited_indices": list(dict.fromkeys(map(int, tokens)))}
        return {"status": "insufficient_evidence", "cited_indices": []}

    def finish(state: DocumentState) -> DocumentState:
        selected = state.get("selected", [])
        status = state.get("status")
        if state["route"] == "clarify":
            status, answer = "clarification", state["clarification"]
        elif status == "answered":
            answer = state["answer"]
        elif state.get("generation_timed_out"):
            status = "insufficient_evidence"
            answer = "La rédaction a pris trop de temps. Les passages BTS retrouvés restent consultables ci-dessous."
        elif selected and not state["request"].generate_answer:
            status, answer = "retrieved", None
        else:
            status = "insufficient_evidence"
            answer = "Les passages disponibles ne permettent pas de fournir une réponse avec des citations vérifiables."
        return {"result": {
            "status": status,
            "answer": answer,
            "plan": state["plan"].model_dump(),
            "retrieval_attempts": state.get("retrieval_attempts", []),
            "selected_passages": [serialize(passage) for passage in selected],
            "generation_attempts": state.get("generation_attempts", []),
            "cited_passages": [
                {"citation": f"S{index}", **serialize(selected[index - 1])}
                for index in state.get("cited_indices", [])
            ],
        }}

    graph = StateGraph(DocumentState)
    for node in (plan, retrieve, read_page, evidence_builder, evidence_repairer, generate, validate_citations, finish):
        graph.add_node(node.__name__, traced(node))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda state: state["route"], {
        "retrieve": "retrieve", "read_page": "read_page", "clarify": "finish",
    })
    graph.add_edge("retrieve", "evidence_builder")
    graph.add_edge("read_page", "evidence_builder")

    def after_evidence(state: DocumentState) -> str:
        if state["selected"]:
            return "generate" if state["request"].generate_answer else "finish"
        if retry_retrieval and state["route"] == "retrieve" and not state.get("repaired"):
            return "evidence_repairer"
        return "finish"

    graph.add_conditional_edges("evidence_builder", after_evidence, ["generate", "finish", "evidence_repairer"])
    graph.add_conditional_edges(
        "evidence_repairer", lambda state: "generate" if state["selected"] else "retrieve",
        ["generate", "retrieve"],
    )
    graph.add_edge("generate", "validate_citations")
    def after_citations(state: DocumentState) -> str:
        if not retry_generation or state["cited_indices"] or state.get("repaired") or state.get("generation_timed_out"):
            return "finish"
        return "evidence_repairer"

    graph.add_conditional_edges("validate_citations", after_citations, ["finish", "evidence_repairer"])
    graph.add_edge("finish", END)
    return graph.compile()


def serialize(passage: RetrievedPassage) -> dict:
    return passage.model_dump(exclude={"vector"})


def traced(node: Callable[[DocumentState], DocumentState]) -> Callable[[DocumentState], DocumentState]:
    def run(state: DocumentState) -> DocumentState:
        started = perf_counter()
        update = node(state)
        return {**update, "trace": [{"node": node.__name__, "ms": round((perf_counter() - started) * 1000, 2)}]}

    return run

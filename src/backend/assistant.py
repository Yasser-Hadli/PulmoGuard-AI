"""Local chat routing. Inference stays in the vision service and Ollama."""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from textwrap import shorten
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from src.rag.config import Settings
from src.rag.document_graph import ANNEX, DocumentRequest, build_document_graph
from src.rag.pipeline import RAGPipeline
from src.rag.agents.answer_agent import AnswerAgent
from src.rag.llm import GroundedAnswerGenerator

from .imaging import engine, exam_dir

LOGGER = logging.getLogger(__name__)


class ChatState(TypedDict, total=False):
    question: str
    exam: dict | None
    exam_count: int
    doc_id: str | None
    allow_image: bool
    task_names: list[str]
    blocks: list[dict]


def enabled(key: str) -> bool:
    return os.getenv(key, "").lower() in {"1", "true", "yes"}


def normalized(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


@cache
def rag_pipeline() -> RAGPipeline:
    settings = Settings(
        ollama_url=os.getenv("PULMOGUARD_OLLAMA_URL") or Settings().ollama_url,
        answer_model=os.getenv("PULMOGUARD_ANSWER_MODEL", "qwen3.5:9b"),
        reranker_mode=os.getenv("PULMOGUARD_RERANKER_MODE", "none"),
    )
    pipeline = RAGPipeline(settings)
    pipeline.embedder.timeout = httpx.Timeout(10.0, connect=4.0)
    pipeline.store.timeout = 8.0
    return pipeline


@cache
def documentary_graph(local_only: bool = False):
    pipeline = rag_pipeline()
    settings = pipeline.settings
    if not local_only and enabled("PULMOGUARD_MCP"):
        from .mcp_client import RemoteRAGTool, read_page
        tool = RemoteRAGTool()
    else:
        tool, read_page = pipeline.rag_tool, None
    return build_document_graph(
        pipeline.query_agent, tool,
        AnswerAgent(GroundedAnswerGenerator(
            settings.ollama_url, settings.answer_model, timeout=30, max_tokens=384,
            context_tokens=3072, keep_alive="30m",
        )),
        settings.metadata_file, settings.extracted_dir,
        page_reader=read_page, return_excerpts_on_timeout=True, retry_retrieval=not local_only, retry_generation=False,
    )


def plan(state: ChatState) -> ChatState:
    question = normalized(state["question"])
    if re.fullmatch(r"(bonjour|salut|bonsoir|merci)[.! ]*", question.strip()):
        return {"task_names": ["greeting"]}
    visual = bool(re.search(r"\b(masque|radio\w*|segmentation|regress\w*|surface\w*|score|classification|resultat\w*|examen\w*)\b", question))
    documentary = bool(re.search(r"\b(bts|btw|annexe|guide|document\w*|page|recommandation\w*|pdf)\b", question))
    catalog = bool(re.search(r"\b(liste|quels|quelles|combien)\b", question) and "dossier" in question)
    describe = bool(re.search(r"\b(decris|decrire|description)\b", question) and visual)
    metrics = bool(re.search(r"\b(metriques?|roc.auc|dice|sensibilites?|specificites?|mae)\b", question))
    tasks = []
    if metrics and not documentary:
        tasks.append("metrics")
    elif catalog:
        tasks.append("exams")
    elif describe:
        tasks.append("describe")
    elif visual:
        tasks.append("vision")
    if documentary or not tasks:
        tasks.append("documentation")
    return {"task_names": tasks}


def vision_block(state: ChatState) -> dict:
    exam = state.get("exam")
    if not exam:
        return {"type": "status", "text": "Sélectionne la radiographie à laquelle tu fais référence."}
    outputs = exam["outputs"]
    values = []
    score = outputs["classification"]
    mask = outputs["segmentation"]
    regression = outputs["regression"]
    if score["status"] == "ok":
        label = "positif" if score["label"] == "positive" else "négatif"
        values.append(f"V8 · score {score['score']:.3f}, seuil {score['threshold']:.3f}, classe prédite {label}.")
    if mask["status"] == "ok":
        states = {"mask_empty": "masque brut vide", "mask_suppressed": "masque retiré par le filtre", "ok": "masque affiché"}
        values.append(f"V9 · {states.get(mask['mask_state'], 'masque disponible')}, "
                      f"surface affichée {mask['surface_pct']:.2f} % de l’image.")
    if regression["status"] == "ok":
        values.append(f"V7b_ft · surface estimée {regression['surface_pct']:.2f} % de l’image.")
    if mask["status"] == regression["status"] == "ok":
        difference = mask["surface_pct"] - regression["surface_pct"]
        values.append(f"Écart entre surface du masque affiché et régression {difference:+.2f} point(s).")
    for name, model_output in outputs.items():
        if model_output["status"] == "unavailable":
            values.append(f"{name.capitalize()} indisponible.")
    if not values:
        values.append("Les résultats de cet examen sont en cours de calcul.")
    return {"type": "vision", "text": "\n".join(values), "exam_id": str(exam["id"]),
            "image": exam["images"].get("overlay")}


ANNEX_TOPICS = {
    "a1": "La prise en charge initiale du pneumothorax spontané",
    "a2": "La résolution du premier épisode de pneumothorax spontané",
    "a3": "La prise en charge de la fuite d’air persistante dans le pneumothorax spontané",
    "a4": "Les différentes approches chirurgicales du pneumothorax",
    "a5": "Les techniques opératoires pour le pneumothorax",
}

def annex_topic(question: str) -> str | None:
    matches = {match.lower() for match in ANNEX.findall(question)}
    scope_request = re.search(r"\b(sujet|theme|perimetre|de quoi (?:parle|traite))\b", normalized(question))
    if len(matches) == 1 and scope_request:
        return ANNEX_TOPICS.get(matches.pop())
    return None


def document_block(state: ChatState) -> dict:
    question = state["question"]
    if state.get("exam") and re.search(r"\b(ce resultat|cette radio|cet examen)\b", normalized(question)):
        question += "\nSujet documentaire : évaluation du pneumothorax en général. Ne pas tirer de conclusion individuelle."
    topic = annex_topic(question)
    plain = normalized(question)
    page_lookup = bool(re.search(r"\bpage\s+\d+\b", plain))
    direct_page = bool(re.search(r"\b(montre|ouvre|affiche|lis)\b", plain)) and page_lookup
    unscoped = not (state.get("doc_id") or page_lookup or ANNEX.search(plain))
    doc_id = state.get("doc_id")
    if unscoped and re.search(r"\bguide (?:du )?bts\b", plain):
        doc_id = "bts_guideline_2023"
    fast_path = bool(topic or page_lookup)
    clinical_query = not fast_path and not re.search(r"\b(auteurs?|affiliations?|correspondance|bibliographie)\b", plain)
    request = DocumentRequest(
        question=question[:900],
        mode="bm25" if fast_path else "hybrid", candidate_k=20, top_k=5,
        doc_id=doc_id,
        use_query_intelligence=False, generate_answer=not (direct_page or topic),
        page=1 if topic else None, clinical_evidence=clinical_query,
        use_reranker=not fast_path and rag_pipeline().settings.reranker_mode != "none",
    )
    local_fallback = False
    try:
        answer = documentary_graph(local_only=fast_path).invoke({"request": request})["result"]
    except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        LOGGER.info("Documentary route failed (%s); trying local BTS retrieval", type(exc).__name__)
        fallback = request.model_copy(update={"mode": "bm25", "generate_answer": False, "use_reranker": False})
        try:
            answer = documentary_graph(local_only=True).invoke({"request": fallback})["result"]
            local_fallback = True
        except (OSError, RuntimeError, ValueError, httpx.HTTPError):
            return {"type": "status", "text": "La recherche BTS est indisponible. Ton message est enregistré."}
    sources = answer["cited_passages"]
    message = answer["answer"]
    passages = [
        {**source, "citation": f"S{index}"}
        for index, source in enumerate(answer.get("selected_passages", []), start=1)
    ]
    if answer["status"] == "retrieved":
        sources = passages
        message = "Voici la page demandée dans le corpus BTS."
        if local_fallback and not (direct_page or topic):
            message = "La synthèse est indisponible. Voici les passages retrouvés par la recherche locale dans le BTS."
        if topic and sources:
            sources = [{**sources[0], "citation": "S1"}]
            message = f"{topic} est le sujet de cette annexe [S1]."
    elif answer["status"] == "insufficient_evidence":
        sources = passages
    if sources and (answer["status"] == "insufficient_evidence" or (local_fallback and not fast_path)):
        protocol_markers = ("gradeprofiler", "revman", "guideline process handbook")
        preview = next((
            source for source in sources
            if not any(marker in source["text"].casefold() for marker in protocol_markers)
        ), None)
        if preview:
            excerpt = shorten(preview["text"], width=440, placeholder="…")
            message = f"{message}\n\nExtrait du BTS, en anglais [{preview['citation']}]\n« {excerpt} »"
    visible_keys = ("id", "title", "page", "text", "doc_id", "citation", "section")
    return {
        "type": "documentary", "text": message,
        "sources": [{key: source[key] for key in visible_keys if key in source} for source in sources],
        "passages": [{key: source[key] for key in visible_keys if key in source} for source in passages],
    }


def describe_block(state: ChatState) -> dict:
    exam = state.get("exam")
    if not exam:
        return {"type": "status", "text": "Sélectionne d’abord une radiographie."}
    if not enabled("PULMOGUARD_MULTIMODAL"):
        return {"type": "status", "text": "La description vision-langage est désactivée sur cette installation."}
    if not state.get("allow_image"):
        return {"type": "status", "text": "Active l’envoi de l’aperçu dans le chat pour demander une description vision-langage."}
    images = ["original"]
    if re.search(r"\b(masque|superposition|zone coloree)\b", normalized(state["question"])):
        if "overlay" not in exam["images"]:
            return {"type": "status", "text": "La superposition n’est pas encore disponible."}
        images.append("overlay")
    try:
        prompt = (Path(__file__).resolve().parents[2] / "prompts/agentic/image_description.md").read_text(encoding="utf-8")
        encoded = [base64.b64encode((exam_dir(exam["id"]) / f"{kind}.png").read_bytes()).decode() for kind in images]
        response = httpx.post(f"{rag_pipeline().settings.ollama_url.rstrip('/')}/api/chat", timeout=httpx.Timeout(90.0, connect=5.0), json={
            "model": os.getenv("PULMOGUARD_VLM_MODEL", "qwen2.5vl:7b"), "stream": False,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": state["question"], "images": encoded}],
            "keep_alive": "2m", "options": {"num_predict": 120, "temperature": 0},
        })
        response.raise_for_status()
        description = response.json()["message"]["content"].strip()
        if not description:
            raise ValueError("Empty description")
    except httpx.TimeoutException:
        return {"type": "status", "text": "Le modèle vision-langage a dépassé le délai. Réessaie une fois le modèle chargé."}
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
        LOGGER.warning("Vision-language service unavailable (%s)", type(exc).__name__)
        return {"type": "status", "text": "La description vision-langage est indisponible."}
    return {"type": "description", "text": description, "exam_id": str(exam["id"])}


def metrics_block(_: ChatState) -> dict:
    path = Path(__file__).resolve().parents[2] / "configs/agentic_model_reference.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    models = registry["models"]
    lines = []
    for name, model in models.items():
        expected = model.get("checkpoint_sha256")
        active = engine.settings[name]
        compatible = (
            expected and expected == engine.checkpoint_hashes[name]
            and active.get("threshold") == model.get("threshold")
            and active.get("grid_size") == model.get("grid_size")
            and active.get("minimum_pixels") == model.get("minimum_pixels")
            and (active.get("gate") or {}).get("threshold") == (model.get("gate") or {}).get("threshold")
        )
        if not compatible:
            continue
        metrics = model["metrics"]
        if name == "classification":
            lines.append(f"{model['model']} · ROC-AUC {metrics['roc_auc']:.3f}, rappel {100 * metrics['recall']:.1f} %.")
        elif name == "segmentation":
            lines.append(f"{model['model']} avec filtre · Dice positif {metrics['with_gate']['dice_positive']:.3f}.")
        else:
            lines.append(f"{model['model']} · MAE équilibrée {metrics['balanced_mae_pp']:.3f} point de pourcentage.")
    return {"type": "record", "text": "Test interne SIIM–ACR.\n" + "\n".join(lines) if lines else
            "Les métriques de référence ne correspondent pas aux modèles ou aux réglages chargés."}


def dispatch(state: ChatState) -> ChatState:
    tasks = {
        "vision": vision_block,
        "metrics": metrics_block,
        "greeting": lambda _: {"type": "record", "text": "Bonjour. Tu peux ajouter une radio ou poser une question sur le corpus BTS."},
        "documentation": document_block,
        "describe": describe_block,
        "exams": lambda state: {"type": "record", "text": f"Ce dossier contient {state['exam_count']} examen(s)."},
    }
    names = state["task_names"]
    if len(names) == 1:
        return {"blocks": [tasks[names[0]](state)]}
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(lambda name: tasks[name](state), names))
    return {"blocks": results}


graph = (
    StateGraph(ChatState)
    .add_node("query_intelligence", plan)
    .add_node("execute_tools", dispatch)
    .add_edge(START, "query_intelligence")
    .add_edge("query_intelligence", "execute_tools")
    .add_edge("execute_tools", END)
    .compile()
)

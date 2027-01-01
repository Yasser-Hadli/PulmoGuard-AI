"""Planner and verifier agents of the chat graph.

The planner picks the agents to run and the verifier checks their output. Both use the
local language model and fall back to fixed rules when it is unavailable.
"""
from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from functools import cache
from pathlib import Path
from time import monotonic
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

LOGGER = logging.getLogger(__name__)
PROMPTS = Path(__file__).resolve().parents[2] / "prompts/agentic"
AgentName = Literal["vision", "documentation", "metrics", "exams", "describe", "greeting"]
PLANNER_TIMEOUT = 12
VERIFIER_TIMEOUT = 30
# Above this gap, in points of image surface, both measures are reported as discordant.
SURFACE_GAP = 2.0


def normalized(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return plain.replace("’", "'")


@cache
def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


class LanguageModel:
    """Small JSON client for the local Ollama server."""

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model
        self._status: tuple[float, dict] | None = None

    def ask(self, system: str, payload: dict, schema: type[BaseModel], *, timeout: float, max_tokens: int):
        response = httpx.post(f"{self.url}/api/chat", timeout=httpx.Timeout(timeout, connect=3.0), json={
            "model": self.model, "stream": False, "think": False, "keep_alive": "30m",
            "format": schema.model_json_schema(),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096},
        })
        response.raise_for_status()
        return schema.model_validate_json(response.json()["message"]["content"])

    def status(self, *required: str) -> dict:
        """Say whether the server answers and which required models are missing."""
        if self._status is None or monotonic() - self._status[0] > 15:
            try:
                response = httpx.get(f"{self.url}/api/tags", timeout=httpx.Timeout(3.0, connect=2.0))
                response.raise_for_status()
                names = {item["name"] for item in response.json()["models"]}
                found = {"reachable": True, "models": names | {name.removesuffix(":latest") for name in names}}
            except (httpx.HTTPError, ValueError, KeyError):
                found = {"reachable": False, "models": set()}
            self._status = (monotonic(), found)
        found = self._status[1]
        missing = [name for name in (self.model, *required) if name not in found["models"]] if found["reachable"] else []
        return {"reachable": found["reachable"], "missing": missing, "ready": found["reachable"] and not missing}


# --- Planner ---------------------------------------------------------------------------

GREETING = re.compile(r"(bonjour|salut|bonsoir|merci)[.! ]*")
METRICS = re.compile(r"\b(metriques?|roc.auc|dice|sensibilites?|specificites?|mae)\b")
CATALOG = re.compile(r"\b(liste|quels?|quelles?|combien|affiche|montre)\b.*\b(examens?|radios?|radiographies?)\b"
                     r".*\b(dossier|discussion)\b|\bcombien\b.*\b(examens?|radios?|radiographies?)\b")
DESCRIBE = re.compile(r"\b(decris|decrire|description)\b")
IMAGE_WORDS = re.compile(r"\b(masque|radio\w*|segmentation|regress\w*|surface\w*|score|classification|resultat\w*|"
                         r"examen\w*|image)\b")
OUTPUT_WORDS = re.compile(r"\b(masque|segmentation|regress\w*|score|classification|surfaces)\b")
THIS_EXAM = re.compile(r"\b(cette|cet|ce|ces|ma|mon|mes|sa|son|ses|derniere?) (?:\w+ )?(radio\w*|examen\w*|image|"
                       r"resultat\w*|surface\w*|score|masque|cliche)\b|\b(affiche|montre|compare|explique) (?:moi )?"
                       r"(?:les?|la|l') ?(resultat\w*|surface\w*|radio\w*|score|masque|examen)\b")
DOCUMENT = re.compile(r"\b(bts|btw|annexe|guide|document\w*|page|recommand\w*|pdf)\b")
CLINICAL = re.compile(
    r"\b(faut[- ]il|doit[- ]on|peut[- ]on|quand|conduite|trait\w*|prise en charge|drain\w*|aspiration|chirurg\w*|"
    r"suivi|sortie|recidiv\w*|avion|plongee|symptom\w*|dyspnee|pleurodese|thoracoscopie|vats|ambulatoire|"
    r"conservat\w*|fuite|spontane\w*|secondaire|primaire|diagnosti\w*|risques?|hospitalis\w*|oxygene)\b"
)
FOLLOW_UP = re.compile(r"^(et|mais|alors|donc|ok|oui|non|sinon|pourquoi|dans ce cas|pour (?:le|la|les|un|une))\b|"
                       r"\b(ca|cela|celui-ci|celle-ci|le meme|la meme)\b")
REFERENCE = re.compile(r"\b(ca|cela|celui-ci|celle-ci|le meme|la meme|ce cas|cette (?:option|methode|technique))\b")


class Plan(BaseModel):
    agents: list[AgentName] = Field(min_length=1, max_length=3)
    question: str = Field(min_length=1, max_length=900)


def is_follow_up(question: str, history: list[dict]) -> bool:
    plain = normalized(question).strip()
    return bool(history) and (bool(FOLLOW_UP.search(plain)) or len(plain.split()) <= 3)


def stands_alone(question: str) -> bool:
    """« Et quand peut-il reprendre l’avion ? » names its own subject, unlike « Et pour un secondaire ? »."""
    plain = normalized(question)
    return len(plain.split()) >= 6 and bool(CLINICAL.search(plain)) and not REFERENCE.search(plain)


def last_question(history: list[dict]) -> str:
    return next((item["content"] for item in reversed(history) if item["role"] == "user"), "")


def merge_question(question: str, history: list[dict]) -> str:
    """Keep the previous question next to a follow-up that does not stand alone."""
    if stands_alone(question):
        return question
    previous = last_question(history)
    return f"{question[:400]}\n(Sujet de la question précédente : {previous[:450]})" if previous else question


def rule_plan(question: str) -> tuple[list[str], bool]:
    """Return the agents chosen by keywords, and whether that choice is unambiguous."""
    plain = normalized(question).strip()
    if GREETING.fullmatch(plain):
        return ["greeting"], True
    document = bool(DOCUMENT.search(plain))
    clinical = bool(CLINICAL.search(plain))
    this_exam = bool(THIS_EXAM.search(plain))
    if METRICS.search(plain) and not document:
        return ["metrics"], True
    if CATALOG.search(plain) and not document and not (clinical and "dossier" not in plain and "discussion" not in plain):
        return ["exams"], True
    agents = []
    if DESCRIBE.search(plain) and IMAGE_WORDS.search(plain):
        agents.append("describe")
    elif this_exam or OUTPUT_WORDS.search(plain) or (IMAGE_WORDS.search(plain) and not (document or clinical)):
        agents.append("vision")
    if document or not agents or (clinical and not this_exam):
        agents.append("documentation")
    confident = (
        agents == ["describe"]
        or (agents == ["documentation"] and (document or clinical))
        or (agents == ["vision"] and bool(this_exam or OUTPUT_WORDS.search(plain)) and not clinical)
        or (len(agents) == 2 and document and this_exam)
    )
    return agents, confident


def plan_message(state: dict, model: LanguageModel | None) -> dict:
    """Choose the agents. Clear requests use the rules, the others use the language model."""
    question, history = state["question"], state.get("history") or []
    agents, confident = rule_plan(question)
    follow_up = is_follow_up(question, history) and agents != ["greeting"]
    if model is not None and (follow_up or not confident):
        try:
            plan = model.ask(prompt("planner"), {
                "message": question[:900], "historique": history[-4:], "radio_selectionnee": bool(state.get("exam")),
            }, Plan, timeout=PLANNER_TIMEOUT, max_tokens=220)
            names = list(dict.fromkeys(plan.agents))
            if "greeting" in names and len(names) > 1:
                names.remove("greeting")
            resolved = question
            if follow_up and not stands_alone(question):
                unchanged = normalized(plan.question).strip(" ?.!") == normalized(question).strip(" ?.!")
                resolved = merge_question(question, history) if unchanged else plan.question
            return {"task_names": names, "resolved_question": resolved, "planner": "llm"}
        except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
            LOGGER.info("Planner unavailable (%s); using the routing rules", type(exc).__name__)
    if follow_up and not confident and (previous := last_question(history)):
        agents = rule_plan(previous)[0]
    return {"task_names": agents, "resolved_question": merge_question(question, history) if follow_up else question,
            "planner": "rules"}


# --- Verifier --------------------------------------------------------------------------

class Check(BaseModel):
    id: int
    verdict: Literal["supported", "partial", "unsupported"]


class Checks(BaseModel):
    checks: list[Check]


CITED = re.compile(r"\[S(\d+)\]")
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")


def percent(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def vision_notes(exam: dict) -> list[str]:
    """List disagreements between the three models for one exam."""
    outputs = exam["outputs"]
    score, mask, surface = (outputs.get(name, {}) for name in ("classification", "segmentation", "regression"))
    notes = []
    if score.get("status") == mask.get("status") == "ok":
        shown = mask.get("mask_state") == "ok" and mask.get("surface_pct", 0) > 0
        if score["label"] == "negative" and shown:
            gate = mask.get("gate_threshold")
            limit = f" ({percent(gate, 4)})" if gate is not None else ""
            notes.append(f"Désaccord : V8 classe la radio négative, mais V9 affiche une zone. Le score "
                         f"{percent(score['score'], 4)} est sous le seuil de classification "
                         f"({percent(score['threshold'], 4)}) et au-dessus du seuil du filtre{limit}. À relire.")
        elif score["label"] == "positive" and not shown:
            notes.append("Désaccord : V8 classe la radio positive, mais aucune zone n’est affichée. À relire.")
    if mask.get("status") == surface.get("status") == "ok":
        gap = abs(mask["surface_pct"] - surface["surface_pct"])
        if gap >= SURFACE_GAP:
            notes.append(f"Les deux mesures de surface s’écartent de {percent(gap)} points. À interpréter avec prudence.")
    return notes


# A sentence about the passages themselves is not a clinical claim.
ABOUT_SOURCES = re.compile(r"\b(?:sources?|passages?|extraits?)\b.*\b(?:fourni|disponible|cité|ne (?:mentionn|précis|permett|donn))|"
                           r"\bil n(?:’|')(?:y a|existe) pas\b.*\b(?:sources|passages|extraits)\b", re.I)


def claims_of(answer: str) -> list[dict]:
    """Split an answer into sentences or list items, with the passages each one cites."""
    claims = []
    for line in answer.splitlines():
        parts = re.split(r"(?<=\])[.;]?\s+(?=[A-ZÀ-Ý•-])|(?<=[.!?])\s+(?=[A-ZÀ-Ý])", line.strip(" -•*\t"))
        for part in parts:
            text = CITED.sub("", part).strip(" .;:*")
            if not text and claims and CITED.search(part):
                claims[-1]["sources"] += [int(item) for item in CITED.findall(part)]
            elif len(text) >= 15 and not ABOUT_SOURCES.search(text) and not part.rstrip().endswith(":"):
                claims.append({"id": len(claims) + 1, "text": text, "sources": [int(i) for i in CITED.findall(part)]})
    return claims


def missing_numbers(text: str, sources: list[str]) -> list[str]:
    """Numbers of a claim that appear in none of its passages."""
    available = {item.replace(",", ".") for source in sources for item in NUMBER.findall(source)}
    words = normalized(" ".join(sources))
    spelled = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven"}
    return [item for item in dict.fromkeys(NUMBER.findall(text))
            if item.replace(",", ".") not in available and not re.search(rf"\b{spelled.get(item, '§')}\b", words)]


def document_check(block: dict, model: LanguageModel | None) -> dict | None:
    """Compare each sentence of a documentary answer with the passages it cites."""
    passages = {int(item["citation"][1:]): item["text"] for item in block.get("passages", [])}
    claims = claims_of(block.get("answer") or "")
    if not claims or not passages:
        return None
    # An introduction or a conclusion often has no citation of its own: read it against the whole answer's passages.
    used = sorted({i for claim in claims for i in claim["sources"] if i in passages})
    general = {claim["id"] for claim in claims if not claim["sources"]}
    for claim in claims:
        claim["sources"] = claim["sources"] or used
    cited = [claim for claim in claims if claim["sources"] and all(i in passages for i in claim["sources"])]
    notes = [f"Sans source : « {claim['text']} »" for claim in claims if claim not in cited]
    wrong = {}
    for claim in cited:
        numbers = missing_numbers(claim["text"], [passages[i] for i in claim["sources"]])
        if numbers:
            wrong[claim["id"]] = f"Valeur absente du passage cité ({', '.join(numbers)}) : « {claim['text']} »"
    verdicts = None
    if model is not None and cited:
        try:
            result = model.ask(prompt("evidence_verifier"), {
                "affirmations": [{"id": c["id"], "texte": c["text"], "sources": [f"S{i}" for i in c["sources"]]}
                                 for c in cited],
                "passages": [{"id": f"S{i}", "texte": passages[i][:1450]} for i in used],
            }, Checks, timeout=VERIFIER_TIMEOUT, max_tokens=40 * len(cited) + 40)
            verdicts = {check.id: check.verdict for check in result.checks}
        except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
            LOGGER.info("Verifier unavailable (%s); keeping the fixed checks", type(exc).__name__)
    partial = []
    for claim in cited:
        verdict = (verdicts or {}).get(claim["id"])
        if claim["id"] in wrong:
            notes.append(wrong[claim["id"]])
        elif verdict == "unsupported":
            notes.append(f"Non confirmé par le passage cité : « {claim['text']} »")
        elif verdict == "partial" and claim["id"] not in general:
            partial.append(f"Confirmé en partie seulement : « {claim['text']} »")
    complete = verdicts is not None and all(claim["id"] in verdicts for claim in cited)
    # A partly confirmed sentence is a detail to read, not an alert.
    status = "warning" if notes else "unchecked" if not complete else "partial" if partial else "ok"
    return {"status": status, "notes": notes + partial, "claims": len(claims)}


def verify_blocks(state: dict, model: LanguageModel | None) -> list[dict]:
    """Order the agents' blocks and attach the verifier's findings to each of them."""
    order = {name: index for index, name in enumerate(state["task_names"])}
    blocks = []
    for name, block in sorted(state.get("agent_blocks") or [], key=lambda item: order.get(item[0], 99)):
        block = dict(block)
        if block["type"] == "vision" and state.get("exam"):
            notes = vision_notes(state["exam"])
            block["check"] = {"status": "warning" if notes else "ok", "notes": notes}
        elif block["type"] == "documentary" and block.get("answer"):
            if check := document_check(block, model):
                block["check"] = check
        block.pop("answer", None)
        blocks.append(block)
    return blocks


def language_model(url: str, model: str) -> LanguageModel | None:
    """Return the shared model, unless the agents are limited to the rules."""
    return None if os.getenv("PULMOGUARD_AGENTS", "llm").lower() == "rules" else LanguageModel(url, model)

"""Lightweight clinical relevance checks for the indexed BTS passages."""
from __future__ import annotations

import re

from .schemas import RetrievedPassage


# Match the same clinical ideas in the normalized query and in the English corpus.
FOLLOW_UP = re.compile(r"\bfollow[- ]up\b|\bfollowed up\b|\bdischarg\w*\b", re.I)
CONSERVATIVE = re.compile(r"\bconservative management\b", re.I)
AIR_TRAVEL = re.compile(r"\b(?:air travel|flying|fly|flights?)\b", re.I)
INITIAL = re.compile(r"\b(?:initial|acute) management\b", re.I)
OVERVIEW = re.compile(r"\b(?:que dit|dit quoi)\b.*\bpneumothorax(?: spontan[ée])?\s*[?!.]*$", re.I)
SIZE = re.compile(r"\bsize of pneumothorax\b", re.I)
SMOKING = re.compile(r"\bsmok\w*\b", re.I)
HIGH_RISK = re.compile(r"\bhigh[- ]risk\b", re.I)
# The BTS guideline also covers pleural infection and malignancy, which are outside this corpus' purpose.
PNEUMOTHORAX = re.compile(r"pneumothora|\b(?:PSP|SSP)\b|\bair[- ]leak", re.I)
OTHER_PLEURAL = re.compile(r"pleural infection|empyema|parapneumonic|\bRAPID\b|malignant pleural|\bMPE\b|"
                           r"mesothelioma|thoracentesis|pleural malignancy|undiagnosed (?:unilateral )?pleural effusion", re.I)
CONSERVATIVE_RECOMMENDATION = re.compile(r"\bconservative management can be considered\b", re.I)
TOPICS = (
    (FOLLOW_UP, "discharge advice respiratory physician follow-up pneumothorax resolution",
     re.compile(r"\bfollowed up by\b|\bfollow-up chest\b", re.I)),
    (CONSERVATIVE, "primary spontaneous pneumothorax conservative management acute recommendations",
     CONSERVATIVE_RECOMMENDATION),
    (AIR_TRAVEL, "air travel flying pneumothorax advice", re.compile(r"\bpatients can fly\b|\bcommercial flights\b", re.I)),
    (INITIAL, "acute management of spontaneous pneumothorax recommendations",
     re.compile(r"\bacute management for spontaneous pneumothorax recommendations\b|"
                r"\binitial treatment of (?:primary spontaneous pneumothorax|PSP)\b", re.I)),
    (HIGH_RISK, "high-risk characteristics pneumothorax haemodynamic compromise hypoxia underlying lung disease",
     re.compile(r"\bhigh[- ]risk characteristics\b", re.I)),
    (SIZE, "size of pneumothorax indication for invasive management symptoms intervention",
     re.compile(r"\bsize of pneumothorax is no longer\b|\bsufficient size to intervene\b", re.I)),
    (SMOKING, "smoking cessation risk of recurrence lifestyle advice",
     re.compile(r"\bsmoking influences\b|\blifestyle advice on issues such as smoking\b", re.I)),
)
ADMIN_SECTIONS = {"correspondence to", "contributors", "references", "declarations of interests"}
ADMIN_TEXT = ("for correspondence", "to cite:", "guideline process handbook", "gradeprofiler", "meta-bias assessment")


def evidence_query(query: str) -> str:
    hints = [hint for topic, hint, _ in TOPICS if topic.search(query)]
    if not hints and OVERVIEW.search(query):
        hints = ["spontaneous pneumothorax summary of recommendations acute management first episode"]
    if not hints and not PNEUMOTHORAX.search(query):
        hints = ["spontaneous pneumothorax"]
    return " ".join([query, *hints])


def clinical_candidates(query: str, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
    topics = [(topic, anchor) for topic, _, anchor in TOPICS if topic.search(query)]
    conservative_only = bool(CONSERVATIVE.search(query)) and len(topics) == 1 and not re.search(
        r"\b(?:compare|difference|versus|ambulatory|aspiration|drainage)\b", query, re.I,
    )
    seen: set[str] = set()
    candidates = []
    covered: set[int] = set()
    for passage in passages:
        text = " ".join(passage.text.casefold().split())
        section = passage.section.strip().casefold()
        if not text or text in seen or section in ADMIN_SECTIONS or any(marker in text for marker in ADMIN_TEXT):
            continue
        if OTHER_PLEURAL.search(passage.text) and not PNEUMOTHORAX.search(passage.text) and not OTHER_PLEURAL.search(query):
            continue
        seen.add(text)
        direct = {index for index, (_, anchor) in enumerate(topics) if anchor.search(text)}
        indirect = {index for index, (topic, _) in enumerate(topics) if topic.search(f"{section} {text}")}
        covered.update(direct)
        score = passage.rerank_score if passage.rerank_score is not None else passage.score
        if FOLLOW_UP.search(query) and not AIR_TRAVEL.search(query) and section.startswith("discharge advice") and direct:
            footer = re.search(r"\bPatients with a persistent closed pneumothorax\b", passage.text, re.I)
            if footer:
                passage = passage.model_copy(update={"text": passage.text[:footer.start()].rstrip()})
        if conservative_only and (recommendation := CONSERVATIVE_RECOMMENDATION.search(passage.text)):
            excerpt = re.split(r"\s*-\s*[►✓]|\n\s*-\s+|(?<=\.)\s+-\s+", passage.text[recommendation.start():], maxsplit=1)[0]
            passage = passage.model_copy(update={"text": excerpt.strip()})
        candidates.append((direct, indirect, score, passage))

    if topics:
        # When all requested topics have direct evidence, adjacent material adds noise.
        candidates = [item for item in candidates if item[0] or (len(covered) < len(topics) and item[1])]
    if not candidates:
        return []
    scores = [score for _, _, score, _ in candidates]
    low, high = min(scores), max(scores)
    return sorted(
        (passage.model_copy(update={"rerank_score": 3 * len(direct) + len(indirect) + (score - low) / (high - low or 1)})
         for direct, indirect, score, passage in candidates),
        key=lambda passage: passage.rerank_score,
        reverse=True,
    )

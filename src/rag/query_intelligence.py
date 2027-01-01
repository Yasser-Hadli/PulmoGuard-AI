from __future__ import annotations

import json
import re
import unicodedata

import httpx

from .schemas import QueryUnderstanding


SYNONYMS = {
    r"\bptx\b": "pneumothorax",
    r"\bpneumo[ -]?thorax\b": "pneumothorax",
    r"\bfuite d(?:['’]|\s+)air persistante\b": "persistent air leak ongoing air leak",
    r"\bfuite d(?:['’]|\s+)air\b": "air leak",
    r"\bprise en charge conservatrice\b": "conservative management",
    r"\bprise en charge ambulatoire\b": "ambulatory management outpatient management",
    r"\bprise en charge initiale\b": "initial management",
    r"\bprise en charge\b": "management",
    r"\bambulatoire\b": "ambulatory outpatient",
    r"\bchirurgie\b": "surgery surgical",
    r"\brécidive\b": "recurrence",
    r"\bavion\b": "flying air travel",
    r"\bsuivi\b": "follow-up",
    r"\b(?:après|apres) (?:la )?sortie\b": "after discharge",
    r"\bthoracoscopie\b": "VATS video-assisted thoracic surgery",
    r"\bthoracotomie\b": "thoracotomy",
    r"\bpleurodèse\b": "pleurodesis",
    r"\bhaut[s]? risque[s]?\b": "high-risk characteristics",
    r"\bpremier épisode\b": "first episode",
    r"\bdrainage thoracique\b": "chest drainage",
    r"\bdrain(?: thoracique)?\b": "chest drain",
    r"\baspiration à l(?:['’]|\s+)aiguille\b": "needle aspiration",
    r"\b(?:à|au moment de|lors de) la sortie\b": "at discharge",
    r"\b(?:surface|taille) (?:visible sur la radio|du pneumothorax|radiographique)\b": "size of pneumothorax",
    r"\b(?:tabac|tabagisme|fumer|cigarettes?)\b": "smoking",
    r"\bplongée\b": "scuba diving",
    r"\b(?:femme enceinte|grossesse)\b": "pregnancy",
    r"\bsous tension\b": "tension pneumothorax",
}


def deterministic_normalize(query: str) -> str:
    cleaned = unicodedata.normalize("NFKC", query).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"(?<=\?)\s*(?:cite|indique|donne)\s+(?:les?\s+)?(?:sources?|passages?|extraits?|document\b).*$",
                     "", cleaned, flags=re.IGNORECASE)
    expanded = cleaned
    for pattern, replacement in SYNONYMS.items():
        expanded = re.sub(pattern, replacement, expanded, flags=re.IGNORECASE)
    return expanded


def _entities(query: str) -> dict[str, list[str]]:
    lower = query.lower()
    entities: dict[str, list[str]] = {}
    domain_terms = [
        "pneumothorax", "vats", "thoracotomy", "pleurodesis", "bullectomy",
        "air leak", "surgery", "surgical", "high-risk", "first episode",
        "conservative", "ambulatory", "chest drainage", "recurrence", "flying",
    ]
    terms = [term for term in domain_terms if term in lower]
    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    if terms:
        entities["clinical_terms"] = terms
    if years:
        entities["years"] = years
    return entities


def _fast_intent(query: str) -> str:
    lower = query.lower()
    if any(term in lower for term in ("recommend", "recommande", "recommandation", "management", "traitement", "prise en charge")):
        return "management_recommendation"
    if any(term in lower for term in ("when", "quand", "dans quels cas", "indication")):
        return "indication_criteria"
    if any(term in lower for term in ("difference", "différence", "versus", " vs ")):
        return "comparison"
    return "clinical_information"


class QueryIntelligence:
    def __init__(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def analyze(self, query: str, use_llm: bool = True) -> QueryUnderstanding:
        normalized = deterministic_normalize(query)
        entities = _entities(normalized)
        has_domain_signal = bool(entities.get("clinical_terms")) or any(
            term in normalized.lower()
            for term in ("pneumothorax", "management", "pleurodesis", "air leak", "recurrence", "flying")
        )
        base = QueryUnderstanding(
            original_query=query,
            normalized_query=normalized,
            intent=_fast_intent(normalized),
            entities=entities,
            reformulations=[normalized],
            confidence=0.92 if has_domain_signal else 0.60,
        )
        # Agentic fast path: the local lexicon and BGE-M3 handle clear domain queries.
        # The LLM is a conditional tool reserved for genuinely ambiguous requests.
        if not use_llm or base.confidence >= 0.80:
            return base
        prompt = f"""Tu normalises une question clinique pour rechercher dans des recommandations BTS 2023 en anglais.
Retourne uniquement un objet JSON avec: normalized_query (anglais, précis), intent, entities (objet de listes), reformulations (2 variantes en anglais), confidence (0 à 1).
Ne réponds pas à la question. Question: {query}"""
        try:
            response = httpx.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "format": "json",
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0, "num_predict": 300},
                },
                timeout=90,
            )
            response.raise_for_status()
            parsed = json.loads(response.json()["message"]["content"])
            llm_query = str(parsed.get("normalized_query", normalized)).strip()
            if "pneumothorax" not in llm_query.lower() and "pneumothorax" in normalized.lower():
                llm_query += " pneumothorax"
            entities = parsed.get("entities") or base.entities
            if isinstance(entities, dict):
                entities = {key: value if isinstance(value, list) else [str(value)] for key, value in entities.items()}
            else:
                entities = base.entities
            reformulations = parsed.get("reformulations") or [normalized]
            if isinstance(reformulations, str):
                reformulations = [reformulations]
            return QueryUnderstanding(
                original_query=query,
                normalized_query=llm_query,
                intent=str(parsed.get("intent", base.intent)),
                entities=entities,
                reformulations=reformulations,
                confidence=float(parsed.get("confidence", 0.8)),
                used_llm=True,
            )
        except Exception:
            return base

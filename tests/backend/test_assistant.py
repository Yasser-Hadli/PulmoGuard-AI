import pytest

from src.backend import assistant as chat
from src.backend.agents import rule_plan
from src.backend.assistant import annex_topic, graph, vision_block


@pytest.fixture(autouse=True)
def no_language_model(monkeypatch):
    monkeypatch.setattr(chat, "chat_model", lambda: None)


def test_mask_request_is_routed_to_local_results():
    state = graph.invoke({"question": "Montre le masque", "exam": None, "exam_count": 2})
    assert state["task_names"] == ["vision"]
    assert state["blocks"][0]["text"].startswith("Sélectionne")


def test_mixed_question_plans_independent_tools():
    agents, _ = rule_plan("Affiche le masque et cherche dans l’annexe A3")
    assert agents == ["vision", "documentation"]


def test_vision_explains_suppression_and_preserves_backend_numbers():
    exam = {
        "id": "demo",
        "images": {"overlay": "/mask.png"},
        "outputs": {
            "classification": {"status": "ok", "score": 0.04, "threshold": 0.126, "label": "negative"},
            "segmentation": {"status": "ok", "surface_pct": 0, "mask_state": "mask_suppressed"},
            "regression": {"status": "ok", "surface_pct": 2.8},
        },
    }
    block = vision_block({"exam": exam})
    assert "masque retiré" in block["text"]
    assert "-2,80" in block["text"]
    assert block["image"] == "/mask.png"


def test_annex_scope_is_distinct_from_a_specific_question():
    assert "pneumothorax spontané" in annex_topic("Quel sujet est traité dans l’annexe A3 du BTS ?")
    assert annex_topic("Quels patients sont exclus de l’annexe A3 ?") is None



def test_model_metrics_are_routed_to_the_registry():
    assert rule_plan("Quelles sont les métriques des modèles ?")[0] == ["metrics"]


def test_documentary_search_falls_back_to_local_passages(monkeypatch):
    from types import SimpleNamespace

    from src.backend import assistant

    def graph(local_only=False):
        def invoke(state):
            if not local_only:
                raise RuntimeError("MCP unavailable")
            request = state["request"]
            assert request.mode == "bm25" and not request.generate_answer
            return {"result": {
                "status": "retrieved", "answer": None, "cited_passages": [],
                "selected_passages": [{"id": "example", "title": "BTS", "page": 3, "doc_id": "bts", "text": "Extrait"}],
            }}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(assistant, "documentary_graph", graph)
    monkeypatch.setattr(assistant, "rag_pipeline", lambda: SimpleNamespace(settings=SimpleNamespace(reranker_mode="none")))
    block = assistant.document_block({"question": "Quels patients sont exclus de l’annexe A3 ?"})
    assert block["type"] == "documentary"
    assert block["sources"][0]["text"] == "Extrait"
    assert "recherche locale" in block["text"]
    assert "« Extrait »" in block["text"]


def test_documentary_chat_generates_from_retrieved_passages(monkeypatch):
    from types import SimpleNamespace

    from src.backend import assistant

    def graph(local_only=False):
        assert not local_only

        def invoke(state):
            request = state["request"]
            assert request.generate_answer and request.clinical_evidence and request.page is None
            assert request.doc_id == "bts_guideline_2023"
            passage = {"id": "example", "title": "BTS", "page": 10, "doc_id": request.doc_id,
                       "text": "Follow-up recommendations", "section": "Discharge advice"}
            return {"result": {
                "status": "answered", "cited_passages": [{**passage, "citation": "S1"}],
                "answer": "Le suivi est recommandé. [S1]", "selected_passages": [passage],
            }}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(assistant, "documentary_graph", graph)
    monkeypatch.setattr(assistant, "rag_pipeline", lambda: SimpleNamespace(settings=SimpleNamespace(reranker_mode="none")))
    block = assistant.document_block({"question": "Que recommande le guide BTS pour le suivi après la sortie ?"})
    assert block["text"] == "Le suivi est recommandé. [S1]"
    assert block["sources"][0]["citation"] == "S1"
    assert block["passages"][0]["text"] == "Follow-up recommendations"

from src.backend.assistant import annex_topic, graph, plan, vision_block


def test_mask_request_is_routed_to_local_results():
    state = graph.invoke({"question": "Montre le masque", "exam": None, "exam_count": 2})
    assert state["task_names"] == ["vision"]
    assert state["blocks"][0]["text"].startswith("Sélectionne")


def test_mixed_question_plans_independent_tools():
    result = plan({"question": "Affiche le masque et cherche dans l’annexe A3"})
    assert result["task_names"] == ["vision", "documentation"]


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
    assert "-2.80" in block["text"]
    assert block["image"] == "/mask.png"


def test_annex_scope_is_distinct_from_a_specific_question():
    assert "pneumothorax spontané" in annex_topic("Quel sujet est traité dans l’annexe A3 du BTS ?")
    assert annex_topic("Quels patients sont exclus de l’annexe A3 ?") is None



def test_model_metrics_are_routed_to_the_registry():
    assert plan({"question": "Quelles sont les métriques des modèles ?"})["task_names"] == ["metrics"]

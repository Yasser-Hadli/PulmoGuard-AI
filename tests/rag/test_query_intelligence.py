from src.rag.query_intelligence import deterministic_normalize


def test_french_medical_synonyms_are_expanded():
    normalized = deterministic_normalize(
        "Prise en charge ambulatoire d'un PTX avec fuite d'air"
    )
    assert "management" in normalized
    assert "pneumothorax" in normalized
    assert "ambulatory" in normalized
    assert "ongoing air leak" in normalized

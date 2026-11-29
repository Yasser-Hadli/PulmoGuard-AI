from src.rag.query_intelligence import deterministic_normalize


def test_french_medical_synonyms_are_expanded():
    normalized = deterministic_normalize(
        "Prise en charge ambulatoire d'un PTX avec fuite d'air"
    )
    assert "management" in normalized
    assert "pneumothorax" in normalized
    assert "ambulatory" in normalized
    assert "air leak" in normalized


def test_persistent_air_leak_gets_specific_expansion():
    normalized = deterministic_normalize("fuite d'air persistante")
    assert "persistent air leak" in normalized
    assert "ongoing air leak" in normalized

from src.rag.evidence import clinical_candidates
from src.rag.query_intelligence import deterministic_normalize
from src.rag.schemas import RetrievedPassage


def test_post_discharge_evidence_filters_cover_and_deduplicates_before_diversification():
    def passage(identifier, section, text, score):
        return RetrievedPassage(id=identifier, doc_id="bts_guideline_2023", page=10, title="BTS",
                                section=section, text=text, score=score)

    query = deterministic_normalize("Que faire pour le suivi après la sortie ? Cite les passages pertinents.")
    assert "after discharge" in query and "Cite" not in query
    evidence = "Patients should be followed up by a respiratory physician."
    combined = evidence + " Patients with a persistent closed pneumothorax should not travel on commercial flights."
    candidates = clinical_candidates(query, [
        passage("cover", "Correspondence to", "Contact and author affiliations", .9),
        passage("initial", "Initial management", "Acute treatment options", .8),
        passage("actual", "Discharge advice", combined, .3),
        passage("duplicate", "Discharge advice", combined, .2),
    ])
    assert [item.id for item in candidates] == ["actual"]
    assert candidates[0].text == evidence

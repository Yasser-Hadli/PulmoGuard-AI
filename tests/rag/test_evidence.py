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


def test_size_question_reaches_the_bts_statement_without_other_pleural_diseases():
    def passage(identifier, text, score):
        return RetrievedPassage(id=identifier, doc_id="bts_guideline_2023", page=8, title="BTS",
                                section="Recommendations", text=text, score=score)

    query = deterministic_normalize("Quel traitement selon la surface du pneumothorax ?")
    assert "size of pneumothorax" in query
    candidates = clinical_candidates(query, [
        passage("infection", "The RAPID score describes high risk in pleural infection.", .9),
        passage("size", "Size of pneumothorax is no longer an indication for invasive management.", .2),
    ])
    assert [item.id for item in candidates] == ["size"]


def test_pleural_infection_is_kept_only_when_requested():
    passage = RetrievedPassage(id="infection", doc_id="bts_guideline_2023", page=19, title="BTS", section="Document",
                               text="Drain pleural infection early.", score=.9)
    assert clinical_candidates("drain advice", [passage]) == []
    assert clinical_candidates("pleural infection advice", [passage]) == [passage.model_copy(update={"rerank_score": 0.0})]

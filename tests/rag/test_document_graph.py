import json
from unittest.mock import Mock

import httpx
import pytest

from src.rag.agents.query_intelligence_agent import QueryPlan
from src.rag.document_graph import DocumentRequest, build_document_graph
from src.rag.schemas import QueryUnderstanding, RetrievedPassage


@pytest.fixture
def workflow(tmp_path, request):
    doc = {"doc_id": "bts_a3_air_leak_2023", "title": "Annexe A3"}
    catalog = tmp_path / "documents.json"
    catalog.write_text(json.dumps([doc]))
    (tmp_path / f"{doc['doc_id']}.json").write_text(json.dumps({
        "document": doc,
        "pages": [{"page": 2, "markdown": "Contenu de la page 2."}],
    }))
    planner = Mock()
    planner.plan.return_value = QueryPlan(
        understanding=QueryUnderstanding(
            original_query="Question", normalized_query="air leak", reformulations=["ongoing air leak"],
        ),
        retrieval_query="air leak",
        strategy="fast_path",
    )
    rag = Mock()
    passage = RetrievedPassage(id="a3-2", text="Extrait A3", page=2, **doc)
    rag.run.return_value = ([passage], {})
    answer = Mock()
    answer.run.return_value = "Réponse documentaire [S1]."
    graph = build_document_graph(planner, rag, answer, catalog, tmp_path,
                                 return_excerpts_on_timeout=getattr(request, "param", False))
    return graph, rag, answer, passage


def ask(graph, question, **kwargs):
    return graph.invoke({"request": DocumentRequest(question=question, **kwargs)})


def test_graph_traces_actual_context_and_citations(workflow):
    graph, rag, answer, passage = workflow
    rag.run.return_value = ([passage, passage.model_copy(update={"id": "duplicate"})], {})
    state = ask(graph, "Quels passages dans l’annexe A3 ?")
    result = state["result"]
    assert result["status"] == "answered"
    assert rag.run.call_args.args[0].doc_id == passage.doc_id
    assert len(result["retrieval_attempts"][0]["passages"]) == 2
    assert answer.run.call_args.args[1] == [passage]
    assert result["generation_attempts"][0]["context"][0]["text"] == passage.text
    assert result["cited_passages"][0]["id"] == passage.id
    assert [step["node"] for step in state["trace"]] == [
        "plan", "retrieve", "evidence_builder", "generate", "validate_citations", "finish",
    ]


def test_reads_exact_page_without_search(workflow):
    graph, rag, answer, _ = workflow
    result = ask(graph, "Montre la page 2 de l’annexe A3", generate_answer=False)["result"]
    assert result["status"] == "retrieved"
    assert result["selected_passages"][0]["text"] == "Contenu de la page 2."
    rag.run.assert_not_called()
    answer.run.assert_not_called()


def test_asks_for_document_when_page_is_ambiguous(workflow):
    graph, rag, answer, _ = workflow
    assert ask(graph, "Montre la page 2")["result"]["status"] == "clarification"
    rag.run.assert_not_called()
    answer.run.assert_not_called()


def test_empty_search_retries_once_with_same_document(workflow):
    graph, rag, answer, passage = workflow
    rag.run.side_effect = [([], {}), ([passage], {})]
    result = ask(graph, "Retrouve les passages de l’annexe A3")["result"]
    first, second = [call.args[0] for call in rag.run.call_args_list]
    assert first.doc_id == second.doc_id == passage.doc_id
    assert second.retrieval_query == "ongoing air leak"
    assert result["status"] == "answered"
    assert answer.run.call_count == 1


def test_unsupported_citation_is_repaired_once_then_withheld(workflow):
    graph, rag, answer, _ = workflow
    answer.run.return_value = "Citation inventée [S9]."
    result = ask(graph, "Cherche dans le corpus")["result"]
    assert result["status"] == "insufficient_evidence"
    assert rag.run.call_count == 1
    assert answer.run.call_count == 2
    assert result["cited_passages"] == []
    assert "[S9]" not in result["answer"]


@pytest.mark.parametrize("workflow", [True], indirect=True)
def test_slow_synthesis_returns_retrieved_passages(workflow):
    graph, _, answer, passage = workflow
    answer.run.side_effect = httpx.ReadTimeout("Ollama timeout")
    result = ask(graph, "Quel est le sujet de l’annexe A3 ?")["result"]
    assert result["status"] == "insufficient_evidence"
    assert "pris trop de temps" in result["answer"]
    assert [item["id"] for item in result["selected_passages"]] == [passage.id]
    assert result["cited_passages"] == []
    assert answer.run.call_count == 1

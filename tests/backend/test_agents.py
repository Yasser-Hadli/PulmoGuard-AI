import httpx
import pytest

from src.backend import agents
from src.backend.agents import Check, Checks, Plan, claims_of, document_check, plan_message, rule_plan, vision_notes


class Model:
    """Stand-in for the language model."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def ask(self, system, payload, schema, **_):
        self.calls.append(payload)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize("question, expected", [
    ("Quels examens faire en cas de pneumothorax spontané ?", ["documentation"]),
    ("Faut-il refaire une radio après la sortie ?", ["documentation"]),
    ("Quel traitement selon la surface du pneumothorax ?", ["documentation"]),
    ("Affiche les examens du dossier", ["exams"]),
    ("Montre le masque", ["vision"]),
    ("Affiche le masque et cherche dans l’annexe A3", ["vision", "documentation"]),
    ("Merci !", ["greeting"]),
])
def test_rules_choose_the_expected_agents(question, expected):
    assert rule_plan(question)[0] == expected


def test_clear_question_does_not_call_the_model():
    model = Model(RuntimeError("unexpected call"))
    assert plan_message({"question": "Montre le masque"}, model)["planner"] == "rules"
    assert model.calls == []


def test_follow_up_is_completed_with_the_conversation():
    history = [{"role": "user", "content": "Quel est le traitement du pneumothorax primaire ?"},
               {"role": "assistant", "content": "Réponse."}]
    full = "Quel est le traitement du pneumothorax secondaire ?"
    state = {"question": "et pour le secondaire ?", "history": history}
    result = plan_message(state, Model(Plan(agents=["documentation"], question=full)))
    assert (result["resolved_question"], result["planner"]) == (full, "llm")
    offline = plan_message(state, Model(httpx.ConnectError("offline")))
    assert offline["planner"] == "rules" and offline["task_names"] == ["documentation"]
    assert "primaire" in offline["resolved_question"] and "secondaire" in offline["resolved_question"]


def test_vision_disagreement_is_reported():
    outputs = {
        "classification": {"status": "ok", "score": 0.056, "threshold": 0.1265, "label": "negative"},
        "segmentation": {"status": "ok", "surface_pct": 0.15, "mask_state": "ok", "gate_threshold": 0.0555},
        "regression": {"status": "ok", "surface_pct": 0.0},
    }
    assert "Désaccord" in vision_notes({"outputs": outputs})[0]
    outputs["classification"] = {"status": "ok", "score": 0.9, "threshold": 0.1265, "label": "positive"}
    assert vision_notes({"outputs": outputs}) == []


def test_document_check_flags_numbers_sources_and_unsupported_claims():
    block = {
        "passages": [{"citation": "S1", "text": "Review the patient after 2-4 weeks. Two visits are usual."}],
        "answer": "Le patient est revu après 2 à 4 semaines. [S1]\nLe contrôle a lieu après 6 mois. [S1]\n"
                  "La chirurgie est toujours nécessaire. [S1]\nLe repos strict est obligatoire.",
    }
    assert [claim["sources"] for claim in claims_of(block["answer"])] == [[1], [1], [1], []]
    verdicts = Checks(checks=[Check(id=1, verdict="supported"), Check(id=2, verdict="supported"),
                              Check(id=3, verdict="unsupported"), Check(id=4, verdict="partial")])
    check = document_check(block, Model(verdicts))
    assert check["status"] == "warning"
    assert [note.split(" :")[0] for note in check["notes"]] == [
        "Valeur absente du passage cité (6)", "Non confirmé par le passage cité"]
    block["answer"] = "Le repos strict est obligatoire.\nLes passages fournis ne précisent pas la durée."
    assert document_check(block, Model(verdicts))["notes"] == ["Sans source : « Le repos strict est obligatoire »"]
    block["answer"] = "Le patient est revu après 2 à 4 semaines. [S1]"
    assert document_check(block, Model(verdicts))["status"] == "ok"
    assert document_check(block, None)["status"] == "unchecked"
    partial = document_check(block, Model(Checks(checks=[Check(id=1, verdict="partial")])))
    assert partial["status"] == "partial" and len(partial["notes"]) == 1


def test_status_names_a_missing_model(monkeypatch):
    request = httpx.Request("GET", "http://ollama")
    monkeypatch.setattr(agents.httpx, "get", lambda *_, **__: httpx.Response(
        200, json={"models": [{"name": "bge-m3:latest"}]}, request=request))
    assert agents.LanguageModel("http://ollama", "qwen").status("bge-m3") == {
        "reachable": True, "missing": ["qwen"], "ready": False}


def test_follow_up_with_its_own_subject_does_not_repeat_the_previous_question():
    history = [{"role": "user", "content": "La prise en charge ambulatoire est-elle recommandée ?"}]
    question = "Et quand le patient peut-il reprendre l’avion ?"
    plan = plan_message({"question": question, "history": history}, None)
    assert plan["task_names"] == ["documentation"] and plan["resolved_question"] == question
    model = Model(Plan(agents=["documentation"], question=history[0]["content"] + " " + question))
    assert plan_message({"question": question, "history": history}, model)["resolved_question"] == question
    short = plan_message({"question": "Dans ce cas, quel suivi ?", "history": history}, None)["resolved_question"]
    assert short.startswith("Dans ce cas") and history[0]["content"] in short

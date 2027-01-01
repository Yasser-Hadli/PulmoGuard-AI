from io import BytesIO
from uuid import UUID, uuid4

import pytest
from pypdf import PdfReader

from src.backend import auth, reports
from src.backend.models import Exam, Report

OUTPUTS = {
    "classification": {"status": "ok", "model": "V8", "score": 0.08, "threshold": 0.1265, "label": "negative"},
    "segmentation": {"status": "ok", "model": "V9", "surface_pct": 1.5, "mask_state": "ok", "gate_threshold": 0.0555},
    "regression": {"status": "ok", "model": "V7b_ft", "surface_pct": 1.1},
}


@pytest.fixture
def exam(client, monkeypatch, tmp_path):
    http, sessions = client
    monkeypatch.setattr(reports, "exam_dir", lambda exam_id: tmp_path / str(exam_id))
    folder = http.post("/folders", json={"first_name": "Nora", "last_name": "<Fictif>", "date_of_birth": "1990-01-01"}).json()
    exam_id = uuid4()
    with sessions.begin() as session:
        session.add(Exam(id=exam_id, folder_id=UUID(folder["folder_id"]), digest="digest", filename="x.dcm",
                         pipeline_key="model", status="running", outputs=OUTPUTS))
    return http, sessions, folder["folder_id"], exam_id


def test_doctor_edits_then_validates_a_report(exam):
    http, sessions, folder_id, exam_id = exam
    route = f"/folders/{folder_id}/exams/{exam_id}/report"
    assert http.get(route).json() is None
    assert http.post(route).status_code == 409  # the analysis is still running
    with sessions.begin() as session:
        session.get(Exam, exam_id).status = "complete"
    draft = http.post(route)
    assert draft.status_code == 201 and draft.json()["status"] == "draft"
    assert "négative" in draft.json()["content"] and "Désaccord" in draft.json()["content"]
    assert http.post(route).status_code == 409
    assert http.post(f"{route}/validate").status_code == 409  # no opinion yet

    edited = {"content": "Texte relu.", "comment": "", "opinion": "disagree"}
    assert http.put(route, json=edited).json()["opinion"] == "disagree"
    assert http.post(f"{route}/validate").status_code == 409  # a disagreement needs a comment
    assert "BROUILLON" in PdfReader(BytesIO(http.get(f"{route}/pdf").content)).pages[0].extract_text()
    http.put(route, json={**edited, "comment": "Pli cutané <b>probable</b>."})
    final = http.post(f"{route}/validate").json()
    assert (final["status"], final["validated_by"]) == ("validated", "Médecin 1")
    assert http.put(route, json=edited).status_code == 409
    text = PdfReader(BytesIO(http.get(f"{route}/pdf").content)).pages[0].extract_text()
    assert "Validé par Médecin 1" in text and "<Fictif>" in text and "ne constitue pas un diagnostic" in text.replace("\n", " ")


def test_report_rights_and_folder_deletion(exam):
    http, sessions, folder_id, exam_id = exam
    route = f"/folders/{folder_id}/exams/{exam_id}/report"
    with sessions.begin() as session:
        session.get(Exam, exam_id).status = "complete"
    assert http.post(route).status_code == 201
    doctor = http.cookies.get(auth.COOKIE)
    http.cookies.clear()
    for name, role in (("doctor-two", "doctor"), ("admin", "admin")):
        auth.store_account(auth.AccountCreate(username=name, display_name=name, password="long-test-password"), role)
    assert http.get(route).status_code == 401
    http.post("/auth/login", json={"username": "doctor-two", "password": "long-test-password"})
    assert [http.get(route).status_code, http.get(f"{route}/pdf").status_code, http.post(f"{route}/validate").status_code] == [404] * 3
    http.post("/auth/login", json={"username": "admin", "password": "long-test-password"})
    assert http.get(route).json()["status"] == "draft"
    assert http.post(f"{route}/validate").status_code == 403
    http.cookies.clear()
    assert http.delete(f"/folders/{folder_id}", headers={"Cookie": f"{auth.COOKIE}={doctor}"}).status_code == 200
    with sessions() as session:
        assert session.query(Report).count() == 0

from datetime import date
import time
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend import api, auth, chat_routes, exams
from src.backend.models import AdminAccess, Base, Conversation, Exam, PatientFolder


@pytest.fixture
def client(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine)
    for module in (api, auth, chat_routes, exams):
        monkeypatch.setattr(module, "SessionFactory", sessions)
    monkeypatch.setattr(auth, "_login_attempts", {})
    # Exercise the session and account logic without expensive password derivation in each fixture.
    monkeypatch.setattr(auth, "password_digest", lambda password, salt: auth.sha256(salt + password.encode()).hexdigest())
    auth.store_account(auth.AccountCreate(username="doctor-one", display_name="Médecin 1",
                                         password="test-password-one"), "doctor")
    monkeypatch.setattr(api.app.state, "enable_vision_worker", False, raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as test_client:
        assert test_client.post("/auth/login", json={
            "username": "doctor-one", "password": "test-password-one",
        }).status_code == 200
        yield test_client, sessions
    engine.dispose()


def create_folder(client, name="Patient"):
    return client.post("/folders", json={
        "first_name": name, "last_name": "Fictif", "date_of_birth": "1990-01-01",
    })


def messages(folder_id, conversation_id):
    return f"/folders/{folder_id}/conversations/{conversation_id}/messages"


def test_creating_folder_creates_conversation_in_same_scope(client):
    http, _ = client
    created = create_folder(http)
    assert created.status_code == 201
    folder = created.json()
    conversations = http.get(f"/folders/{folder['folder_id']}/conversations").json()
    assert [conversation["id"] for conversation in conversations] == [folder["conversation_id"]]


def test_creation_rolls_back_if_conversation_fails(client):
    http, sessions = client

    def reject_conversation(*args):
        raise RuntimeError("conversation insert failed")

    event.listen(Conversation, "before_insert", reject_conversation)
    try:
        assert create_folder(http).status_code == 500
        with sessions() as session:
            assert session.scalar(select(func.count()).select_from(PatientFolder)) == 0
    finally:
        event.remove(Conversation, "before_insert", reject_conversation)


def test_messages_are_scoped_and_can_be_read_in_order(client):
    http, _ = client
    first = create_folder(http, "Premier").json()
    second = create_folder(http, "Second").json()
    route = messages(first["folder_id"], first["conversation_id"])
    wrong_route = messages(second["folder_id"], first["conversation_id"])

    first_message = http.post(route, json={"content": "Bonjour"}).json()
    assert http.post(route, json={"content": "Deuxième message"}).status_code == 201
    assert http.get(wrong_route).status_code == 404
    assert http.post(wrong_route, json={"content": "Message hors dossier"}).status_code == 404
    assert [message["content"] for message in http.get(route).json()] == ["Bonjour", "Deuxième message"]
    assert [message["content"] for message in http.get(route, params={"after_id": first_message["id"]}).json()] == [
        "Deuxième message",
    ]


def test_untrusted_site_cannot_create_folder(client):
    http, sessions = client
    denied = http.post("/folders", headers={"Origin": "https://unrelated.example"}, json={
        "first_name": "Fictif", "last_name": "Test", "date_of_birth": "1990-01-01",
    })
    assert denied.status_code == 403
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(PatientFolder)) == 0


def test_upload_creates_a_message_and_scopes_the_gallery(client, monkeypatch, tmp_path):
    http, sessions = client
    monkeypatch.setattr(exams, "SessionFactory", sessions)
    monkeypatch.setattr(chat_routes, "SessionFactory", sessions)
    monkeypatch.setattr(exams, "exam_dir", lambda exam_id: tmp_path / str(exam_id))
    monkeypatch.setattr(exams, "checked_pixels", lambda _: (None, None))
    monkeypatch.setattr(exams, "resize", lambda *_: None)
    monkeypatch.setattr(exams, "save_png", lambda _, path: path.touch())
    folder = create_folder(http).json()
    folder_route = f"/folders/{folder['folder_id']}"
    with sessions.begin() as session:
        another = Conversation(folder_id=UUID(folder["folder_id"]))
        session.add(another)
        session.flush()
        another_id = another.id

    gallery = f"{folder_route}/conversations/{folder['conversation_id']}/exams"
    other_gallery = f"{folder_route}/conversations/{another_id}/exams"
    assert http.get(gallery).json() == []

    def upload(contents, conversation_id=folder["conversation_id"]):
        return http.post(f"{folder_route}/exams", files={"file": ("test.dcm", contents)},
                         data={"conversation_id": conversation_id})

    assert upload(b"discarded", str(uuid4())).status_code == 404
    first = upload(b"first")
    second = upload(b"second")
    duplicate = upload(b"first")
    assert first.status_code == second.status_code == duplicate.status_code == 202
    first, second, duplicate = first.json(), second.json(), duplicate.json()
    assert first["id"] == duplicate["id"] != second["id"]
    assert [exam["id"] for exam in http.get(gallery).json()] == [first["id"], second["id"]]
    assert http.get(other_gallery).json() == []
    history = http.get(messages(folder["folder_id"], folder["conversation_id"])).json()
    assert history == [exam["attachment"] for exam in (first, second, duplicate)]
    assert [message["details"]["exam_id"] for message in history] == [first["id"], second["id"], first["id"]]
    assert all(message["role"] == "user" and message["details"]["kind"] == "exam_attachment" for message in history)
    assert http.post(f"{folder_route}/conversations/{another_id}/chat",
                     json={"content": "Montre le masque", "exam_id": first["id"]}).status_code == 404



def test_delete_folder_removes_only_its_messages_and_exam_files(client, monkeypatch, tmp_path):
    http, sessions = client
    first = create_folder(http, "À effacer").json()
    second = create_folder(http, "À garder").json()
    for folder in (first, second):
        route = messages(folder["folder_id"], folder["conversation_id"])
        assert http.post(route, json={"content": "Fictif"}).status_code == 201
    exam_id = uuid4()
    with sessions.begin() as session:
        session.add(Exam(id=exam_id, folder_id=UUID(first["folder_id"]), digest="digest", filename="x.dcm",
                         pipeline_key="model", status="running", outputs={}))
    directory = tmp_path / str(exam_id)
    directory.mkdir()
    (directory / "source.dcm").write_bytes(b"fiction")
    monkeypatch.setattr(api, "exam_dir", lambda identifier: tmp_path / str(identifier))

    url = f"/folders/{first['folder_id']}"
    assert http.delete(url).status_code == 409
    assert directory.exists()
    with sessions.begin() as session:
        session.get(Exam, exam_id).status = "complete"
    response = http.delete(url)
    assert response.json() == {"files_removed": True}
    assert not directory.exists()
    assert http.get(messages(first["folder_id"], first["conversation_id"])).status_code == 404
    assert http.get(messages(second["folder_id"], second["conversation_id"])).json()[0]["content"] == "Fictif"


def test_chat_deadline_preserves_user_message_and_stores_status(client, monkeypatch):
    http, sessions = client
    monkeypatch.setattr(chat_routes, "SessionFactory", sessions)
    monkeypatch.setattr(chat_routes, "CHAT_TIMEOUT", 0.02)

    def slow_reply(_):
        time.sleep(0.10)
        return {}

    monkeypatch.setattr(chat_routes.graph, "invoke", slow_reply)
    folder = create_folder(http).json()
    route = messages(folder["folder_id"], folder["conversation_id"])
    reply = http.post(route.removesuffix("/messages") + "/chat", json={"content": "Que dit le BTS ?"})
    assert reply.status_code == 200
    records = http.get(route).json()
    assert records[0]["content"] == "Que dit le BTS ?"
    assert "trop de temps" in records[1]["content"]



def test_admin_sees_doctor_records_and_radios_but_cannot_write(client, monkeypatch, tmp_path):
    http, sessions = client
    monkeypatch.setattr(exams, "exam_dir", lambda exam_id: tmp_path / str(exam_id))
    admin = auth.store_account(auth.AccountCreate(username="admin", display_name="Admin",
                                                  password="test-admin-password"), "admin")
    assert http.get("/admin/doctors").status_code == 403
    first = create_folder(http).json()
    route = f"/folders/{first['folder_id']}"
    history = messages(first["folder_id"], first["conversation_id"])
    assert http.post(history, json={"content": "Message du médecin"}).status_code == 201
    exam_id = uuid4()
    with sessions.begin() as session:
        session.add(Exam(id=exam_id, folder_id=UUID(first["folder_id"]), digest="digest", filename="x.dcm",
                         pipeline_key="model", status="complete", outputs={}))
    directory = tmp_path / str(exam_id)
    directory.mkdir()
    (directory / "original.png").write_bytes(b"preview")
    radio = f"{route}/exams/{exam_id}/images/original"

    doctor_cookie = http.cookies.get(auth.COOKIE)
    assert http.post("/auth/logout").status_code == 200
    assert http.get(history, headers={"Cookie": f"{auth.COOKIE}={doctor_cookie}"}).status_code == 401
    assert http.get(radio).status_code == 401
    assert http.post("/auth/login", json={"username": "admin", "password": "test-admin-password"}).json()["id"] == str(admin.id)
    doctor = http.get("/admin/doctors").json()[0]
    assert doctor["folder_count"] == 1
    assert [folder["id"] for folder in http.get(f"/admin/doctors/{doctor['id']}/folders").json()] == [first["folder_id"]]
    assert http.get(f"{route}/conversations").json()[0]["id"] == first["conversation_id"]
    assert http.get(history).json()[0]["content"] == "Message du médecin"
    assert http.get(radio).content == b"preview"
    assert http.get(radio).headers["cache-control"] == "private, no-store"
    assert create_folder(http).status_code == 403
    assert http.delete(route).status_code == 403
    assert http.post(f"{route}/exams/{exam_id}/retry").status_code == 403
    assert http.post(history, json={"content": "Modification interdite"}).status_code == 403
    assert http.post(history.removesuffix("/messages") + "/chat", json={"content": "Question"}).status_code == 403
    with sessions() as session:
        access = session.scalar(select(AdminAccess))
        assert (access.admin_id, access.folder_id) == (admin.id, UUID(first["folder_id"]))

    legacy = uuid4()
    with sessions.begin() as session:
        session.add(PatientFolder(id=legacy, first_name="Ancien", last_name="Dossier",
                                  date_of_birth=date(1990, 1, 1)))
    second = http.post("/admin/doctors", json={"username": "doctor-two", "display_name": "Médecin 2",
                                             "password": "test-password-two"})
    assert second.status_code == 201
    second_id = second.json()["id"]
    assert [folder["id"] for folder in http.get("/admin/unassigned-folders").json()] == [str(legacy)]
    assignment = f"/admin/unassigned-folders/{legacy}"
    assert http.patch(assignment, json={"doctor_id": str(admin.id)}).status_code == 404
    assert http.patch(assignment, json={"doctor_id": second_id}).status_code == 204
    assert http.patch(assignment, json={"doctor_id": doctor["id"]}).status_code == 409
    assert http.post("/auth/login", json={"username": "doctor-two", "password": "test-password-two"}).status_code == 200
    assert [folder["id"] for folder in http.get("/folders").json()] == [str(legacy)]
    assert http.get(history).status_code == 404
    assert http.get(radio).status_code == 404
    assert http.post(f"{route}/exams/{exam_id}/retry").status_code == 404

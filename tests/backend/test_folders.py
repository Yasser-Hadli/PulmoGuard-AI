import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend import api
from src.backend.models import Base, Conversation, PatientFolder


@pytest.fixture
def client(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine)
    monkeypatch.setattr(api, "SessionFactory", sessions)
    monkeypatch.setattr(api.app.state, "enable_vision_worker", False, raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as test_client:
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

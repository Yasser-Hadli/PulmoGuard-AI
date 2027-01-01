"""Shared client: an in-memory database and one signed-in doctor."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend import api, assistant, auth, chat_routes, exams, reports
from src.backend.models import Base


@pytest.fixture
def client(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine)
    for module in (api, auth, chat_routes, exams, reports):
        monkeypatch.setattr(module, "SessionFactory", sessions)
    monkeypatch.setattr(auth, "_login_attempts", {})
    # Tests never call the local language model.
    monkeypatch.setattr(assistant, "chat_model", lambda: None)
    monkeypatch.setattr(chat_routes, "chat_model", lambda: None)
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

from contextlib import asynccontextmanager
from os import getenv
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from .chat_routes import router as chat_router
from .database import SessionFactory
from .exams import demo_router, router as exam_router
from .imaging import VisionWorker
from .models import Conversation, Message, PatientFolder
from .schemas import (
    ConversationRead,
    FolderCreate,
    FolderCreated,
    FolderRead,
    MessageCreate,
    MessageRead,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "enable_vision_worker", True):
        worker = VisionWorker()
        worker.thread.start()
        try:
            yield
        finally:
            worker.close()
    else:
        yield


app = FastAPI(title="PulmoGuard AI · API locale", version="0.2.0", lifespan=lifespan)
app.include_router(exam_router)
app.include_router(demo_router)
MESSAGE_ROUTE = "/folders/{folder_id}/conversations/{conversation_id}/messages"


@app.middleware("http")
async def enforce_local_write_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        parsed = urlsplit(origin)
        local_hosts = {"localhost", "127.0.0.1", "[::1]"}
        allowed = {f"http://{host}:{port}" for host in local_hosts
                   for port in {"5173", getenv("PULMOGUARD_API_PORT", "8020")}}
        if parsed.scheme != "http" or origin not in allowed:
            return JSONResponse({"detail": "Origine du navigateur non autorisée"}, status_code=403)
    return await call_next(request)



@app.get("/health")
def health() -> dict[str, str]:
    try:
        with SessionFactory() as session:
            session.execute(text("SELECT 1"))
    except OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PostgreSQL indisponible") from exc
    return {"status": "ok", "database": "postgresql"}


@app.post("/folders", status_code=status.HTTP_201_CREATED)
def create_folder(request: FolderCreate) -> FolderCreated:
    with SessionFactory.begin() as session:
        folder = PatientFolder(**request.model_dump())
        session.add(folder)
        session.flush()

        conversation = Conversation(folder_id=folder.id)
        session.add(conversation)
        session.flush()
        return FolderCreated(folder_id=folder.id, conversation_id=conversation.id)


@app.get("/folders")
def list_folders(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[FolderRead]:
    with SessionFactory() as session:
        query = select(PatientFolder).order_by(PatientFolder.created_at.desc(), PatientFolder.id)
        return [FolderRead.model_validate(folder) for folder in session.scalars(query.offset(offset).limit(limit))]


@app.get("/folders/{folder_id}/conversations")
def list_conversations(folder_id: UUID) -> list[ConversationRead]:
    with SessionFactory() as session:
        if session.get(PatientFolder, folder_id) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Dossier introuvable")
        query = select(Conversation).where(Conversation.folder_id == folder_id)
        query = query.order_by(Conversation.created_at, Conversation.id)
        return [ConversationRead.model_validate(item) for item in session.scalars(query)]


def require_conversation(
    session: Session, folder_id: UUID, conversation_id: UUID, *, lock: bool = False,
) -> None:
    match = select(Conversation.id).where(
        Conversation.id == conversation_id, Conversation.folder_id == folder_id,
    )
    if lock:
        match = match.with_for_update()
    if session.scalar(match) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation introuvable dans ce dossier")


@app.post(MESSAGE_ROUTE, status_code=status.HTTP_201_CREATED)
def add_message(folder_id: UUID, conversation_id: UUID, request: MessageCreate) -> MessageRead:
    with SessionFactory.begin() as session:
        require_conversation(session, folder_id, conversation_id, lock=True)
        message = Message(conversation_id=conversation_id, role="user", content=request.content)
        session.add(message)
        session.flush()
        return MessageRead.model_validate(message)


@app.get(MESSAGE_ROUTE)
def list_messages(
    folder_id: UUID,
    conversation_id: UUID,
    after_id: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    latest: bool = False,
) -> list[MessageRead]:
    with SessionFactory() as session:
        require_conversation(session, folder_id, conversation_id)
        query = select(Message).where(Message.conversation_id == conversation_id, Message.id > after_id)
        order = Message.id.desc() if latest else Message.id
        rows = session.scalars(query.order_by(order).limit(limit)).all()
        if latest:
            rows.reverse()
        return [MessageRead.model_validate(message) for message in rows]


app.include_router(chat_router)
frontend = Path("web/dist")
if (frontend / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="website")

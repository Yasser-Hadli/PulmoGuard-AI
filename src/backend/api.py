from contextlib import asynccontextmanager
import logging
from os import getenv
from shutil import rmtree
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from .auth import AccountRead, CurrentAccount, folder_access, require_admin, require_doctor, router as auth_router
from .chat_routes import router as chat_router
from .database import SessionFactory
from .exams import demo_router, router as exam_router
from .imaging import VisionWorker, exam_dir
from .mcp_client import document_tool_session
from .models import Account, Conversation, Exam, Message, PatientFolder, Report
from .reports import router as report_router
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
    async with document_tool_session():
        worker = None
        if getattr(app.state, "enable_vision_worker", True):
            worker = VisionWorker()
            worker.thread.start()
        try:
            yield
        finally:
            if worker is not None:
                worker.close()


app = FastAPI(title="PulmoGuard AI · API locale", version="0.2.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(exam_router)
app.include_router(demo_router)
app.include_router(report_router)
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
    response = await call_next(request)
    if request.url.path.startswith(("/folders", "/auth", "/admin")):
        response.headers["Cache-Control"] = "private, no-store"
    return response


FIELD_MESSAGES = {
    "username": "L’identifiant doit contenir 3 à 80 caractères : lettres sans accent, chiffres, point, tiret, _ ou @, sans espace.",
    "password": "Le mot de passe doit contenir entre 12 et 128 caractères.",
    "new_password": "Le nouveau mot de passe doit contenir entre 12 et 128 caractères.",
    "display_name": "Le nom affiché doit contenir entre 1 et 100 caractères.",
}


@app.exception_handler(RequestValidationError)
async def explain_invalid_field(_: Request, exc: RequestValidationError):
    """Name the invalid field in French, without sending back the submitted value."""
    fields = [str(error["loc"][-1]) for error in exc.errors()]
    known = next((FIELD_MESSAGES[field] for field in fields if field in FIELD_MESSAGES), None)
    return JSONResponse({"detail": known or f"Valeur invalide : {', '.join(dict.fromkeys(fields))}."}, status_code=422)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        with SessionFactory() as session:
            session.execute(text("SELECT 1"))
    except OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "PostgreSQL indisponible") from exc
    return {"status": "ok", "database": "postgresql"}


@app.post("/folders", status_code=status.HTTP_201_CREATED)
def create_folder(request: FolderCreate, account: AccountRead = Depends(require_doctor)) -> FolderCreated:
    with SessionFactory.begin() as session:
        folder = PatientFolder(**request.model_dump(), owner_id=account.id)
        session.add(folder)
        session.flush()

        conversation = Conversation(folder_id=folder.id)
        session.add(conversation)
        session.flush()
        return FolderCreated(folder_id=folder.id, conversation_id=conversation.id)


@app.get("/folders")
def list_folders(
    account: CurrentAccount,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[FolderRead]:
    with SessionFactory() as session:
        query = select(PatientFolder).where(PatientFolder.owner_id == account.id)
        query = query.order_by(PatientFolder.created_at.desc(), PatientFolder.id)
        return [FolderRead.model_validate(folder) for folder in session.scalars(query.offset(offset).limit(limit))]


@app.get("/admin/doctors/{doctor_id}/folders", dependencies=[Depends(require_admin)])
def doctor_folders(doctor_id: UUID, limit: int = Query(default=50, ge=1, le=100),
                   offset: int = Query(default=0, ge=0)) -> list[FolderRead]:
    with SessionFactory() as session:
        if session.scalar(select(Account.id).where(Account.id == doctor_id, Account.role == "doctor")) is None:
            raise HTTPException(404, "Compte médecin introuvable.")
        query = select(PatientFolder).where(PatientFolder.owner_id == doctor_id)
        query = query.order_by(PatientFolder.created_at.desc(), PatientFolder.id)
        return [FolderRead.model_validate(folder) for folder in session.scalars(query.offset(offset).limit(limit))]


@app.delete("/folders/{folder_id}", dependencies=[Depends(folder_access)])
def delete_folder(folder_id: UUID) -> dict[str, bool]:
    with SessionFactory.begin() as session:
        folder = session.scalar(select(PatientFolder.id).where(PatientFolder.id == folder_id).with_for_update())
        if folder is None:
            raise HTTPException(404, "Dossier introuvable")
        exams = session.execute(select(Exam.id, Exam.status).where(Exam.folder_id == folder_id).with_for_update()).all()
        if any(exam.status == "running" for exam in exams):
            raise HTTPException(409, "Une radiographie est en cours d’analyse. Réessaie après son traitement.")
        conversations = session.scalars(select(Conversation.id)
                                        .where(Conversation.folder_id == folder_id).with_for_update()).all()
        session.execute(delete(Message).where(Message.conversation_id.in_(conversations)))
        session.execute(delete(Conversation).where(Conversation.folder_id == folder_id))
        session.execute(delete(Report).where(Report.exam_id.in_([exam.id for exam in exams])))
        session.execute(delete(Exam).where(Exam.folder_id == folder_id))
        session.execute(delete(PatientFolder).where(PatientFolder.id == folder_id))
    files_removed = True
    for exam in exams:
        try:
            rmtree(exam_dir(exam.id))
        except FileNotFoundError:
            pass
        except OSError:
            logging.getLogger(__name__).exception("Unable to remove files for exam %s", exam.id)
            files_removed = False
    return {"files_removed": files_removed}


@app.get("/folders/{folder_id}/conversations", dependencies=[Depends(folder_access)])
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


@app.post(MESSAGE_ROUTE, status_code=status.HTTP_201_CREATED, dependencies=[Depends(folder_access)])
def add_message(folder_id: UUID, conversation_id: UUID, request: MessageCreate) -> MessageRead:
    with SessionFactory.begin() as session:
        require_conversation(session, folder_id, conversation_id, lock=True)
        message = Message(conversation_id=conversation_id, role="user", content=request.content)
        session.add(message)
        session.flush()
        return MessageRead.model_validate(message)


@app.get(MESSAGE_ROUTE, dependencies=[Depends(folder_access)])
def list_messages(
    folder_id: UUID,
    conversation_id: UUID,
    after_id: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    latest: bool = False,
    before_id: int | None = Query(default=None, ge=1),
) -> list[MessageRead]:
    with SessionFactory() as session:
        require_conversation(session, folder_id, conversation_id)
        query = select(Message).where(Message.conversation_id == conversation_id, Message.id > after_id)
        if before_id is not None:
            query = query.where(Message.id < before_id)
        order = Message.id.desc() if latest else Message.id
        rows = session.scalars(query.order_by(order).limit(limit)).all()
        if latest:
            rows.reverse()
        return [MessageRead.model_validate(message) for message in rows]


app.include_router(chat_router)
frontend = Path("web/dist")
if (frontend / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="website")

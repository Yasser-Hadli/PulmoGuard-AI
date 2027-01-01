from __future__ import annotations

import hashlib
import os
from functools import cache
from pathlib import Path
from shutil import rmtree
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.vision.data.dicom import index_dicoms, resize

from .auth import current_account, folder_access
from .database import SessionFactory
from .imaging import ASSETS, LIMIT, STEPS, checked_pixels, engine, exam_dir, save_png
from .models import Conversation, Exam, Message, PatientFolder
from .schemas import MessageRead

router = APIRouter(prefix="/folders/{folder_id}/exams", dependencies=[Depends(folder_access)])
demo_router = APIRouter()


class DemoSelection(BaseModel):
    image_id: str = Field(min_length=1, max_length=100)
    conversation_id: UUID | None = None


@cache
def demo_index() -> dict[str, Path]:
    directory = os.getenv("PULMOGUARD_DEMO_DICOM_DIR")
    if not directory:
        return {}
    try:
        return index_dicoms(directory)
    except (OSError, ValueError):
        return {}


@demo_router.get("/demo-cases", dependencies=[Depends(current_account)])
def demo_cases() -> list[dict]:
    available = demo_index()
    return [{"id": image_id, "label": label} for label, image_id in engine.settings.get("examples", {}).items()
            if image_id in available]


@router.post("/select", status_code=202)
def select_demo_exam(folder_id: UUID, request: DemoSelection) -> dict:
    if request.image_id not in engine.settings.get("examples", {}).values():
        raise HTTPException(404, "Exemple introuvable")
    image_path = demo_index().get(request.image_id)
    if image_path is None:
        raise HTTPException(404, "Exemple non disponible sur cette machine")
    with image_path.open("rb") as source:
        return store_exam(folder_id, source, "exemple-siim.dcm", request.conversation_id)


def conversation_exams(session, folder_id: UUID, conversation_id: UUID) -> list[Exam]:
    if session.scalar(select(Conversation.id).where(
        Conversation.id == conversation_id, Conversation.folder_id == folder_id,
    )) is None:
        raise HTTPException(404, "Discussion introuvable dans ce dossier")
    attachments = session.scalars(select(Message.details).where(
        Message.conversation_id == conversation_id,
        Message.details["kind"].as_string() == "exam_attachment",
    ).order_by(Message.id))
    ids = list(dict.fromkeys(UUID(details["exam_id"]) for details in attachments))
    if not ids:
        return []
    exams = {exam.id: exam for exam in session.scalars(select(Exam).where(
        Exam.folder_id == folder_id, Exam.id.in_(ids),
    ))}
    return [exams[exam_id] for exam_id in ids if exam_id in exams]


@demo_router.get("/folders/{folder_id}/conversations/{conversation_id}/exams",
                 dependencies=[Depends(folder_access)])
def list_conversation_exams(folder_id: UUID, conversation_id: UUID) -> list[dict]:
    with SessionFactory() as session:
        return [exam_payload(exam) for exam in conversation_exams(session, folder_id, conversation_id)]


def get_exam(session, folder_id: UUID, exam_id: UUID, *, lock: bool = False) -> Exam:
    query = select(Exam).where(Exam.folder_id == folder_id, Exam.id == exam_id)
    exam = session.scalar(query.with_for_update() if lock else query)
    if exam is None:
        raise HTTPException(404, "Examen introuvable dans ce dossier")
    return exam


def exam_payload(exam: Exam) -> dict:
    directory = exam_dir(exam.id)
    outputs = {step: exam.outputs.get(step, {"status": "pending"}) for step in STEPS}
    # A new pipeline or retry can leave an old preview image on disk.
    assets = {"original"} if (directory / "original.png").is_file() else set()
    if outputs["segmentation"]["status"] == "ok":
        assets.update(kind for kind in ASSETS - {"original"} if (directory / f"{kind}.png").is_file())
    return {"id": exam.id, "folder_id": exam.folder_id, "filename": exam.filename,
            "status": exam.status, "created_at": exam.created_at, "outputs": outputs,
            "images": {kind: f"/folders/{exam.folder_id}/exams/{exam.id}/images/{kind}" for kind in sorted(assets)}}


@router.post("", status_code=202)
def upload_exam(folder_id: UUID, file: UploadFile, conversation_id: UUID | None = Form(None)) -> dict:
    with SessionFactory() as session:
        if session.get(PatientFolder, folder_id) is None:
            raise HTTPException(404, "Dossier introuvable")
    return store_exam(folder_id, file.file, file.filename or "radiographie.dcm", conversation_id)


def store_exam(folder_id: UUID, source, filename: str, conversation_id: UUID | None = None) -> dict:
    filename = Path(filename).name[:255] or "radiographie.dcm"
    exam_id = uuid4()
    directory = exam_dir(exam_id)
    directory.mkdir(parents=True)
    saved = False
    try:
        digest = hashlib.sha256()
        source_path = directory / "source.dcm"
        size = 0
        with source_path.open("wb") as output:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > LIMIT:
                    raise HTTPException(413, "La taille maximale est de 15 Mio")
                output.write(block)
                digest.update(block)
        try:
            image, _ = checked_pixels(source_path)
        except Exception as exc:
            raise HTTPException(422, "Radiographie DICOM monochrome illisible ou non prise en charge") from exc
        save_png(resize(image, 640), directory / "original.png")
        new = False
        with SessionFactory.begin() as session:
            # Serialize uploads within a folder so repeated files share one exam.
            if session.scalar(select(PatientFolder.id).where(PatientFolder.id == folder_id).with_for_update()) is None:
                raise HTTPException(404, "Dossier introuvable")
            conversation = select(Conversation.id).where(Conversation.folder_id == folder_id)
            if conversation_id is None:
                conversation = conversation.order_by(Conversation.created_at, Conversation.id).limit(1)
            else:
                conversation = conversation.where(Conversation.id == conversation_id)
            thread_id = session.scalar(conversation.with_for_update())
            if thread_id is None:
                raise HTTPException(404, "Discussion introuvable dans ce dossier")
            exam = session.scalar(select(Exam).where(Exam.folder_id == folder_id, Exam.digest == digest.hexdigest())
                                  .with_for_update())
            if exam is None:
                new = True
                exam = Exam(id=exam_id, folder_id=folder_id, filename=filename,
                            digest=digest.hexdigest(), pipeline_key=engine.revision, status="queued", outputs={})
                session.add(exam)
                session.flush()
            elif exam.pipeline_key != engine.revision and exam.status not in {"queued", "running"}:
                exam.pipeline_key, exam.status, exam.outputs = engine.revision, "queued", {}
            result = exam_payload(exam)
            attachment = Message(conversation_id=thread_id, role="user", content=filename,
                                 details={"kind": "exam_attachment", "exam_id": str(exam.id)})
            session.add(attachment)
            session.flush()
            result["attachment"] = MessageRead.model_validate(attachment).model_dump(mode="json")
        saved = new
        return result
    finally:
        if not saved:
            rmtree(directory)


@router.get("")
def list_exams(folder_id: UUID) -> list[dict]:
    with SessionFactory() as session:
        if session.get(PatientFolder, folder_id) is None:
            raise HTTPException(404, "Dossier introuvable")
        rows = session.scalars(select(Exam).where(Exam.folder_id == folder_id).order_by(Exam.created_at.desc(), Exam.id))
        return [exam_payload(row) for row in rows]


@router.get("/{exam_id}")
def read_exam(folder_id: UUID, exam_id: UUID) -> dict:
    with SessionFactory() as session:
        return exam_payload(get_exam(session, folder_id, exam_id))


@router.post("/{exam_id}/retry", status_code=202)
def retry_exam(folder_id: UUID, exam_id: UUID) -> dict:
    with SessionFactory.begin() as session:
        exam = get_exam(session, folder_id, exam_id, lock=True)
        if exam.status not in {"queued", "running"}:
            if exam.pipeline_key != engine.revision:
                exam.pipeline_key, exam.outputs = engine.revision, {}
            if exam.status != "complete" or not exam.outputs:
                exam.status = "queued"
                exam.outputs = {step: value for step, value in exam.outputs.items() if value["status"] == "ok"}
                if exam.outputs.get("segmentation", {}).get("gate_status") == "unavailable":
                    exam.outputs = {key: value for key, value in exam.outputs.items() if key != "segmentation"}
        return exam_payload(exam)


@router.get("/{exam_id}/images/{kind}")
def image_for_exam(folder_id: UUID, exam_id: UUID, kind: str):
    with SessionFactory() as session:
        data = exam_payload(get_exam(session, folder_id, exam_id))
        if kind not in data["images"]:
            raise HTTPException(404, "Image indisponible")
    return FileResponse(exam_dir(exam_id) / f"{kind}.png", media_type="image/png",
                        headers={"Cache-Control": "private, no-store"})

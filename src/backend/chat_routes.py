from __future__ import annotations

import json
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from pydantic import BaseModel

from .assistant import graph, normalized, rag_pipeline
from .database import SessionFactory
from .exams import exam_payload, get_exam
from .models import Conversation, Exam, Message
from .schemas import MessageCreate, MessageRead

router = APIRouter()


class ChatRequest(MessageCreate):
    exam_id: UUID | None = None
    allow_image: bool = False


class ChatReply(BaseModel):
    user_message: MessageRead
    assistant_message: MessageRead


@router.post("/folders/{folder_id}/conversations/{conversation_id}/chat")
def chat(folder_id: UUID, conversation_id: UUID, request: ChatRequest) -> ChatReply:
    with SessionFactory.begin() as session:
        conversation = session.scalar(select(Conversation.id).where(
            Conversation.id == conversation_id, Conversation.folder_id == folder_id,
        ).with_for_update())
        if conversation is None:
            raise HTTPException(404, "Conversation introuvable dans ce dossier")
        count = session.scalar(select(func.count()).select_from(Exam).where(Exam.folder_id == folder_id))
        exam = None
        if request.exam_id:
            exam = get_exam(session, folder_id, request.exam_id)
        elif count == 1 or "derniere radio" in normalized(request.content):
            exam = session.scalars(select(Exam).where(Exam.folder_id == folder_id)
                                   .order_by(Exam.created_at.desc(), Exam.id).limit(1)).first()
        active_exam = exam_payload(exam) if exam else None
        doc_id = None
        if any(word in normalized(request.content) for word in ("ce document", "cette annexe", "ce pdf", "du meme document")):
            previous = session.scalar(select(Message).where(Message.conversation_id == conversation_id,
                                                            Message.role == "assistant")
                                      .order_by(Message.id.desc()).limit(1))
            if previous:
                documents = {source["doc_id"] for block in previous.details.get("blocks", [])
                             for source in block.get("sources", [])}
                if len(documents) == 1:
                    doc_id = documents.pop()
        user = Message(conversation_id=conversation_id, content=request.content, role="user",
                       details={"exam_id": str(exam.id)} if exam else {})
        session.add(user)
        session.flush()
        user_message = MessageRead.model_validate(user)

    result = graph.invoke({"question": request.content, "exam": active_exam, "exam_count": count, "doc_id": doc_id, "allow_image": request.allow_image})
    blocks = result["blocks"]
    content = "\n\n".join(block["text"] for block in blocks if block.get("text"))
    with SessionFactory.begin() as session:
        # Use the same per-conversation lock as the direct message endpoint.
        session.execute(select(Conversation.id).where(Conversation.id == conversation_id).with_for_update())
        assistant = Message(conversation_id=conversation_id, content=content, role="assistant",
                            details={"blocks": blocks, "routes": result["task_names"], "reply_to": user_message.id})
        session.add(assistant)
        session.flush()
        return ChatReply(user_message=user_message, assistant_message=MessageRead.model_validate(assistant))


@router.get("/documents/{doc_id}/pdf")
def document_pdf(doc_id: str):
    settings = rag_pipeline().settings
    catalog = json.loads(settings.metadata_file.read_text(encoding="utf-8"))
    document = next((item for item in catalog if item["doc_id"] == doc_id), None)
    if document:
        path = settings.raw_dir / document["filename"]
        if path.is_file():
            return FileResponse(path, media_type="application/pdf")
    raise HTTPException(404, "PDF indisponible")

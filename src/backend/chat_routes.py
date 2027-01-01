from __future__ import annotations

import asyncio
import json
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from anyio import to_thread
from sqlalchemy import select
from pydantic import BaseModel

from .agents import normalized, rule_plan
from .assistant import chat_model, graph, rag_pipeline, vision_block
from .auth import current_account, folder_access
from .database import SessionFactory
from .exams import conversation_exams, exam_payload
from .models import Conversation, Message
from .schemas import MessageCreate, MessageRead

router = APIRouter()
CHAT_TIMEOUT = 95
HISTORY_MESSAGES = 6


class ChatRequest(MessageCreate):
    exam_id: UUID | None = None
    allow_image: bool = False


class ChatReply(BaseModel):
    user_message: MessageRead
    assistant_message: MessageRead


def conversation_history(session, conversation_id: UUID) -> list[dict]:
    """Return the last exchanges of this conversation, without the uploaded exams."""
    rows = session.scalars(select(Message).where(Message.conversation_id == conversation_id)
                           .order_by(Message.id.desc()).limit(3 * HISTORY_MESSAGES))
    recent = [{"role": row.role, "content": row.content[:400]} for row in rows
              if (row.details or {}).get("kind") != "exam_attachment"]
    return recent[:HISTORY_MESSAGES][::-1]


def prepare_chat(folder_id: UUID, conversation_id: UUID, request: ChatRequest):
    with SessionFactory.begin() as session:
        conversation = session.scalar(select(Conversation.id).where(
            Conversation.id == conversation_id, Conversation.folder_id == folder_id,
        ).with_for_update())
        if conversation is None:
            raise HTTPException(404, "Conversation introuvable dans ce dossier")
        exams = conversation_exams(session, folder_id, conversation_id)
        exam = None
        if request.exam_id:
            exam = next((item for item in exams if item.id == request.exam_id), None)
            if exam is None:
                raise HTTPException(404, "Radiographie introuvable dans cette discussion")
        elif exams and (len(exams) == 1 or "derniere radio" in normalized(request.content)):
            exam = exams[-1]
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
        history = conversation_history(session, conversation_id)
        user = Message(conversation_id=conversation_id, content=request.content, role="user",
                       details={"exam_id": str(exam.id)} if exam else {})
        session.add(user)
        session.flush()
        user_message = MessageRead.model_validate(user)

    return user_message, {"question": request.content, "exam": active_exam, "exam_count": len(exams),
                          "doc_id": doc_id, "allow_image": request.allow_image, "history": history}


def save_reply(conversation_id: UUID, user_message: MessageRead, result: dict) -> ChatReply:
    blocks = result["blocks"]
    content = "\n\n".join(block["text"] for block in blocks if block.get("text"))
    with SessionFactory.begin() as session:
        # Use the same per-conversation lock as the direct message endpoint.
        existing = session.scalar(select(Conversation.id).where(Conversation.id == conversation_id).with_for_update())
        if existing is None:
            raise HTTPException(404, "Discussion supprimée pendant la réponse")
        assistant = Message(conversation_id=conversation_id, content=content, role="assistant",
                            details={"blocks": blocks, "routes": result["task_names"],
                                     "planner": result.get("planner"), "reply_to": user_message.id})
        session.add(assistant)
        session.flush()
        return ChatReply(user_message=user_message, assistant_message=MessageRead.model_validate(assistant))


@router.post("/folders/{folder_id}/conversations/{conversation_id}/chat",
             dependencies=[Depends(folder_access)])
async def chat(folder_id: UUID, conversation_id: UUID, request: ChatRequest) -> ChatReply:
    user_message, context = await to_thread.run_sync(prepare_chat, folder_id, conversation_id, request)
    tasks, _ = rule_plan(request.content)
    timeout = 100 if "describe" in tasks else CHAT_TIMEOUT
    try:
        result = await asyncio.wait_for(
            to_thread.run_sync(graph.invoke, context, abandon_on_cancel=True), timeout=timeout,
        )
    except TimeoutError:
        blocks = [vision_block(context)] if "vision" in tasks else []
        blocks.append({"type": "status", "text": "Le serveur a mis trop de temps à répondre. Ton message est enregistré. Tu peux réessayer."})
        result = {"blocks": blocks, "task_names": tasks}
    return await to_thread.run_sync(save_reply, conversation_id, user_message, result)


@router.get("/assistant/status", dependencies=[Depends(current_account)])
def assistant_status() -> dict:
    """Say whether written answers are available, without exposing the server address."""
    model = chat_model()
    if model is None:
        return {"ready": True, "reachable": True, "missing": []}
    return model.status(rag_pipeline().settings.embedding_model)


@router.get("/documents/{doc_id}/pdf", dependencies=[Depends(current_account)])
def document_pdf(doc_id: str):
    settings = rag_pipeline().settings
    catalog = json.loads(settings.metadata_file.read_text(encoding="utf-8"))
    document = next((item for item in catalog if item["doc_id"] == doc_id), None)
    if document:
        path = settings.raw_dir / document["filename"]
        if path.is_file():
            return FileResponse(path, media_type="application/pdf")
    raise HTTPException(404, "PDF indisponible")

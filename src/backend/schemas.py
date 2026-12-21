from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
MessageContent = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class FolderCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_name: Name
    last_name: Name
    date_of_birth: date


class FolderRead(FolderCreate):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    created_at: datetime


class FolderCreated(BaseModel):
    folder_id: UUID
    conversation_id: UUID


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    folder_id: UUID
    created_at: datetime


class MessageCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: MessageContent


class MessageRead(MessageCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: UUID
    role: Literal["user", "assistant"]
    details: dict = Field(default_factory=dict)
    created_at: datetime

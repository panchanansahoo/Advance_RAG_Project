"""
Conversations API — CRUD endpoints for managing chat conversations and history.

PRD §20: Conversation Memory.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database.repositories.conversation_repo import ConversationRepository
from backend.api.auth import get_user_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])


def generate_conversation_title(query: str) -> str:
    """Generate a clean, concise ChatGPT-style conversation title from the first prompt."""
    if not query:
        return "New Chat"

    text = query.strip()

    # Strip conversational prefixes
    prefixes = [
        r"^(?:please\s+)?(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me|explain|show\s+me|help\s+me\s+with|summarize|give\s+me|find|search\s+for)?\s*",
        r"^(?:please\s+)?(?:tell\s+me\s+about|explain\s+to\s+me|give\s+me|summarize\s+the|summarize|analyze\s+the|analyze)\s*",
        r"^(?:what\s+is|what\s+are|what's|who\s+is|who\s+are|where\s+is|how\s+to|how\s+do\s+i|how\s+does)\s*",
        r"^(?:i\s+want\s+to\s+know\s+about|i\s+need\s+help\s+with)\s*",
    ]
    cleaned = text
    for pat in prefixes:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()

    if len(cleaned) < 3:
        cleaned = text

    # Strip optional leading "the "
    cleaned = re.sub(r"^the\s+", "", cleaned, flags=re.IGNORECASE).strip()

    # Strip trailing punctuation
    cleaned = re.sub(r"[?!.,:;\"']+$", "", cleaned).strip()

    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]

    # Truncate at word boundary up to ~42 characters
    if len(cleaned) > 42:
        cutoff = cleaned[:42].rfind(" ")
        if cutoff > 18:
            cleaned = cleaned[:cutoff].strip() + "..."
        else:
            cleaned = cleaned[:40].strip() + "..."

    return cleaned or "New Chat"


# ── Schemas ─────────────────────────────────────────────────

class ConversationCreate(BaseModel):
    title: Optional[str] = "New Conversation"


class ConversationUpdate(BaseModel):
    title: str


class MessageOut(BaseModel):
    id: UUID
    role: str
    content: str
    citations: list = Field(default_factory=list)
    created_at: str


class ConversationOut(BaseModel):
    id: UUID
    title: Optional[str]
    created_at: str
    updated_at: Optional[str] = None
    messages: List[MessageOut] = Field(default_factory=list)


class ConversationListOut(BaseModel):
    conversations: List[ConversationOut]
    total: int


# ── Endpoints ───────────────────────────────────────────────

@router.post("", response_model=ConversationOut, status_code=201, include_in_schema=False)
@router.post("/", response_model=ConversationOut, status_code=201)
async def create_conversation(
    body: ConversationCreate,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Create a new conversation."""
    repo = ConversationRepository(db)
    owner_key = await get_user_key(request, response)
    conv = await repo.create_conversation(title=body.title, owner_key=owner_key)
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=str(conv.created_at),
    )


@router.get("", response_model=ConversationListOut, include_in_schema=False)
@router.get("/", response_model=ConversationListOut)
async def list_conversations(
    request: Request,
    response: Response,
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
):
    """List all conversations, newest first."""
    repo = ConversationRepository(db)
    owner_key = await get_user_key(request, response)
    conversations, total = await repo.list_conversations(
        skip=skip, limit=limit, owner_key=owner_key
    )
    return ConversationListOut(
        conversations=[
            ConversationOut(
                id=c.id,
                title=c.title,
                created_at=str(c.created_at),
                updated_at=str(c.updated_at) if c.updated_at else None,
            )
            for c in conversations
        ],
        total=total,
    )


@router.get("/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: UUID,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Get a conversation with all its messages."""
    repo = ConversationRepository(db)
    owner_key = await get_user_key(request, response)
    conv = await repo.get_conversation(conversation_id, owner_key=owner_key)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=str(conv.created_at),
        updated_at=str(conv.updated_at) if conv.updated_at else None,
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                citations=m.citations or [],
                created_at=str(m.created_at),
            )
            for m in sorted(conv.messages, key=lambda m: m.created_at)
        ],
    )


@router.put("/{conversation_id}", response_model=ConversationOut)
@router.patch("/{conversation_id}", response_model=ConversationOut)
async def update_conversation(
    conversation_id: UUID,
    body: ConversationUpdate,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Update a conversation's title."""
    repo = ConversationRepository(db)
    owner_key = await get_user_key(request, response)
    conv = await repo.update_conversation_title(
        conversation_id, body.title, owner_key=owner_key
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=str(conv.created_at),
        updated_at=str(conv.updated_at) if conv.updated_at else None,
    )


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: UUID,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Delete a conversation and all its messages."""
    repo = ConversationRepository(db)
    owner_key = await get_user_key(request, response)
    deleted = await repo.delete_conversation(conversation_id, owner_key=owner_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")

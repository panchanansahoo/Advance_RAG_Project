"""CRUD operations for Conversation and Message records."""

from __future__ import annotations

from typing import List, Optional
from uuid import UUID

from datetime import datetime, timezone

from sqlalchemy import select, func, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.database.models import Conversation, Message


class ConversationRepository:
    """Async repository wrapping Conversation and Message table operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    # ── Conversations ───────────────────────────────────────

    async def create_conversation(
        self, title: Optional[str] = None, owner_key: Optional[str] = None
    ) -> Conversation:
        """Create a new conversation."""
        conversation = Conversation(title=title or "New Conversation", owner_key=owner_key)
        self.session.add(conversation)
        await self.session.commit()
        await self.session.refresh(conversation)
        return conversation

    async def get_conversation(
        self, conversation_id: UUID, owner_key: Optional[str] = None
    ) -> Optional[Conversation]:
        """Get a conversation by ID with its messages."""
        filters = [Conversation.id == conversation_id]
        if owner_key is not None:
            filters.append(Conversation.owner_key == owner_key)
        result = await self.session.execute(
            select(Conversation)
            .where(*filters)
            .options(selectinload(Conversation.messages))
        )
        return result.scalar_one_or_none()

    async def list_conversations(
        self, skip: int = 0, limit: int = 50, owner_key: Optional[str] = None
    ) -> tuple[List[Conversation], int]:
        """List all conversations ordered by most recent."""
        filters = [Conversation.owner_key == owner_key] if owner_key is not None else []
        count_result = await self.session.execute(
            select(func.count(Conversation.id)).where(*filters)
        )
        total = count_result.scalar_one()

        result = await self.session.execute(
            select(Conversation)
            .where(*filters)
            .order_by(Conversation.updated_at.desc().nulls_last(), Conversation.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        conversations = list(result.scalars().all())
        return conversations, total

    async def update_conversation_title(
        self, conversation_id: UUID, title: str, owner_key: Optional[str] = None
    ) -> Optional[Conversation]:
        """Update a conversation's title."""
        conv = await self.get_conversation(conversation_id, owner_key=owner_key)
        if conv is None:
            return None
        conv.title = title
        await self.session.commit()
        await self.session.refresh(conv)
        return conv

    async def delete_conversation(
        self, conversation_id: UUID, owner_key: Optional[str] = None
    ) -> bool:
        """Delete a conversation and all its messages (cascade)."""
        filters = [Conversation.id == conversation_id]
        if owner_key is not None:
            filters.append(Conversation.owner_key == owner_key)
        result = await self.session.execute(select(Conversation).where(*filters))
        conv = result.scalar_one_or_none()
        if conv is None:
            return False
        await self.session.delete(conv)
        await self.session.commit()
        return True

    # ── Messages ────────────────────────────────────────────

    async def add_message(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        citations: Optional[list] = None,
        metadata: Optional[dict] = None,
        owner_key: Optional[str] = None,
    ) -> Message:
        """Add a message to a conversation."""
        if owner_key is not None:
            conversation = await self.get_conversation(conversation_id, owner_key=owner_key)
            if conversation is None:
                raise ValueError("Conversation not found")
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations or [],
            metadata_=metadata or {},
        )
        self.session.add(message)
        await self.session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=datetime.now(timezone.utc))
        )
        await self.session.commit()
        await self.session.refresh(message)
        return message

    async def get_recent_messages(
        self, conversation_id: UUID, limit: int = 10, owner_key: Optional[str] = None
    ) -> List[Message]:
        """
        Get the most recent messages for a conversation.

        Args:
            conversation_id: The conversation to fetch from.
            limit: Maximum number of messages to return (default: 10 = ~5 turns).

        Returns:
            Messages ordered chronologically (oldest first).
        """
        conversation_filters = [Conversation.id == conversation_id]
        if owner_key is not None:
            conversation_filters.append(Conversation.owner_key == owner_key)
        result = await self.session.execute(
            select(Message)
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(*conversation_filters)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        # Return in chronological order
        messages.reverse()
        return messages

    async def get_memory_data(
        self,
        conversation_id: UUID,
        owner_key: Optional[str] = None,
        summary_threshold: int = 12,
        recent_count: int = 6,
    ) -> tuple[Optional[Conversation], List[Message], List[Message], int]:
        """Load a conversation's unsummarized older messages and recent context."""
        conversation_filters = [Conversation.id == conversation_id]
        if owner_key is not None:
            conversation_filters.append(Conversation.owner_key == owner_key)
        result = await self.session.execute(
            select(Conversation).where(*conversation_filters)
        )
        conversation = result.scalar_one_or_none()
        if conversation is None:
            return None, [], [], 0

        count_result = await self.session.execute(
            select(func.count(Message.id)).where(
                Message.conversation_id == conversation_id
            )
        )
        total_count = count_result.scalar_one()
        recent_limit = (
            recent_count if total_count > summary_threshold else summary_threshold
        )
        recent_result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(recent_limit)
        )
        recent_messages = list(recent_result.scalars().all())
        recent_messages.reverse()

        older_count = total_count - len(recent_messages)
        summarized_count = min(
            max(conversation.memory_message_count or 0, 0), older_count
        )
        pending_count = older_count - summarized_count
        pending_messages: List[Message] = []
        if pending_count:
            pending_result = await self.session.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.asc(), Message.id.asc())
                .offset(summarized_count)
                .limit(pending_count)
            )
            pending_messages = list(pending_result.scalars().all())

        return conversation, pending_messages, recent_messages, total_count

    async def update_memory_summary(
        self,
        conversation: Conversation,
        summary: str,
        summarized_message_count: int,
    ) -> None:
        """Persist a summary and the number of messages it covers."""
        conversation.memory_summary = summary
        conversation.memory_message_count = summarized_message_count
        await self.session.commit()

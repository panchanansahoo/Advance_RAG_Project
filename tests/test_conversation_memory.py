import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.database import connection as db_connection
from backend.database.connection import Base
from backend.database.models import Conversation, Message
from backend.database.repositories.conversation_repo import ConversationRepository
from backend.generation.memory import ConversationMemoryManager


def test_memory_summary_is_reused_and_recent_messages_remain_raw(monkeypatch):
    class FakeLLM:
        async def generate(self, messages, **kwargs):
            return "Updated summary of earlier turns."

    monkeypatch.setattr(
        "backend.generation.memory.get_llm",
        lambda: FakeLLM(),
    )

    older = [SimpleNamespace(role="user", content="Earlier question")]
    recent = [SimpleNamespace(role="assistant", content="Recent answer")]
    manager = ConversationMemoryManager()
    context, summary, succeeded = asyncio.run(
        manager.build_context(
            recent,
            existing_summary="Existing summary.",
            messages_to_summarize=older,
        )
    )

    assert succeeded
    assert summary == "Updated summary of earlier turns."
    assert "Updated summary of earlier turns." in context
    assert "**Assistant**: Recent answer" in context
    assert "Earlier question" not in context


def test_memory_keeps_older_messages_when_summary_generation_fails(monkeypatch):
    class FailedLLM:
        async def generate(self, messages, **kwargs):
            raise RuntimeError("LLM unavailable")

    monkeypatch.setattr(
        "backend.generation.memory.get_llm",
        lambda: FailedLLM(),
    )

    older = [SimpleNamespace(role="user", content="Keep this older question")]
    recent = [SimpleNamespace(role="assistant", content="Recent answer")]
    context, summary, succeeded = asyncio.run(
        ConversationMemoryManager().build_context(
            recent,
            existing_summary="Existing summary.",
            messages_to_summarize=older,
        )
    )

    assert not succeeded
    assert summary == "Existing summary."
    assert "Keep this older question" in context
    assert "Recent answer" in context


def test_repository_tracks_only_unsummarized_older_messages():
    async def exercise_repository():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        async with session_factory() as session:
            conversation = Conversation(owner_key="test-owner", title="Memory test")
            session.add(conversation)
            await session.flush()

            first_message_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
            for index in range(14):
                session.add(
                    Message(
                        conversation_id=conversation.id,
                        role="user" if index % 2 == 0 else "assistant",
                        content=f"message-{index}",
                        created_at=first_message_at + timedelta(seconds=index),
                    )
                )
            await session.commit()

            repository = ConversationRepository(session)
            loaded, pending, recent, total = await repository.get_memory_data(
                conversation.id,
                owner_key="test-owner",
                summary_threshold=12,
                recent_count=6,
            )
            assert loaded is not None
            assert total == 14
            assert [message.content for message in pending] == [
                f"message-{index}" for index in range(8)
            ]
            assert [message.content for message in recent] == [
                f"message-{index}" for index in range(8, 14)
            ]

            await repository.update_memory_summary(loaded, "Summary", len(pending))
            loaded, pending, recent, total = await repository.get_memory_data(
                conversation.id,
                owner_key="test-owner",
                summary_threshold=12,
                recent_count=6,
            )
            assert loaded.memory_summary == "Summary"
            assert loaded.memory_message_count == 8
            assert pending == []
            assert len(recent) == 6
            await engine.dispose()

    asyncio.run(exercise_repository())


def test_init_db_adds_memory_columns_to_existing_conversations(monkeypatch):
    async def exercise_migration():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "CREATE TABLE conversations ("
                    "id CHAR(32) PRIMARY KEY, title VARCHAR(512), "
                    "created_at DATETIME NOT NULL, updated_at DATETIME)"
                )
            )

        monkeypatch.setattr(db_connection, "_get_engine", lambda: engine)
        await db_connection.init_db()
        async with engine.connect() as connection:
            columns = await connection.run_sync(
                lambda sync_connection: {
                    column["name"]
                    for column in inspect(sync_connection).get_columns(
                        "conversations"
                    )
                }
            )
        await engine.dispose()
        return columns

    columns = asyncio.run(exercise_migration())

    assert {"owner_key", "memory_summary", "memory_message_count"} <= columns

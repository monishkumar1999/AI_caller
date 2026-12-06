import json
import os
import uuid
from typing import Any

import psycopg


def _pg_conninfo() -> str:
    """Convert SQLAlchemy DATABASE_URL to a standard psycopg connection string."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def ensure_chat_tables() -> None:
    """Create conversation persistence tables if they do not exist."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    id UUID PRIMARY KEY,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id UUID NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_id
                    ON chat_messages(conversation_id, id);
                """
            )
        await conn.commit()


async def save_user_turn(
    conversation_id: str | None,
    title_seed: str,
    provider: str,
    model: str,
    user_message: str,
) -> str:
    """Ensure a conversation row exists and store the incoming user message."""
    conv_id = conversation_id or str(uuid.uuid4())
    try:
        uuid.UUID(conv_id)
    except ValueError:
        conv_id = str(uuid.uuid4())

    title = title_seed.strip().replace("\n", " ")[:60] or "New Conversation"
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO chat_conversations (id, title, provider, model)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET provider = EXCLUDED.provider,
                    model = EXCLUDED.model,
                    updated_at = NOW();
                """,
                (conv_id, title, provider, model),
            )
            await cur.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, sources)
                VALUES (%s, 'user', %s, '[]'::jsonb);
                """,
                (conv_id, user_message),
            )
        await conn.commit()
    return conv_id


async def save_assistant_turn(conversation_id: str, content: str, sources: list[str]) -> None:
    """Persist the completed assistant reply and retrieved RAG sources."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO chat_messages (conversation_id, role, content, sources)
                VALUES (%s, 'assistant', %s, %s::jsonb);
                """,
                (conversation_id, content, json.dumps(sources)),
            )
            await cur.execute(
                "UPDATE chat_conversations SET updated_at = NOW() WHERE id = %s;",
                (conversation_id,),
            )
        await conn.commit()


async def list_conversations(limit: int = 30) -> list[dict[str, Any]]:
    """List saved conversations ordered by most recently updated."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id::text, title, provider, model, updated_at
                FROM chat_conversations
                ORDER BY updated_at DESC
                LIMIT %s;
                """,
                (limit,),
            )
            rows = await cur.fetchall()
    return [
        {
            "id": row[0],
            "title": row[1],
            "provider": row[2],
            "model": row[3],
            "updated_at": row[4].isoformat(),
        }
        for row in rows
    ]


async def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Fetch a saved conversation and all of its messages."""
    uuid.UUID(conversation_id)
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id::text, title, provider, model, updated_at
                FROM chat_conversations
                WHERE id = %s;
                """,
                (conversation_id,),
            )
            conv = await cur.fetchone()
            if not conv:
                return None
            await cur.execute(
                """
                SELECT role, content, sources
                FROM chat_messages
                WHERE conversation_id = %s
                ORDER BY id ASC;
                """,
                (conversation_id,),
            )
            msgs = await cur.fetchall()
    return {
        "id": conv[0],
        "title": conv[1],
        "provider": conv[2],
        "model": conv[3],
        "updated_at": conv[4].isoformat(),
        "messages": [
            {
                "role": m[0],
                "content": m[1],
                "sources": m[2] if isinstance(m[2], list) else [],
            }
            for m in msgs
        ],
    }


async def rename_conversation(conversation_id: str, new_title: str) -> bool:
    """Rename a saved conversation. Returns False if not found."""
    uuid.UUID(conversation_id)
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "UPDATE chat_conversations SET title = %s WHERE id = %s RETURNING id;",
                (new_title, conversation_id),
            )
            updated = await cur.fetchone()
        await conn.commit()
    return updated is not None


async def delete_conversation(conversation_id: str) -> bool:
    """Delete a saved conversation. Returns False if not found."""
    uuid.UUID(conversation_id)
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM chat_conversations WHERE id = %s RETURNING id;",
                (conversation_id,),
            )
            deleted = await cur.fetchone()
        await conn.commit()
    return deleted is not None

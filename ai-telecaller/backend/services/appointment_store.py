import json
import re
import uuid
from typing import Any

import psycopg

from services.chat_store import _pg_conninfo

VALID_APPOINTMENT_STATUSES = ("pending", "confirmed", "completed", "cancelled")

_APPOINTMENT_MARKER = re.compile(r"APPOINTMENT_RECORD\s*:\s*(\{.*\})", re.DOTALL)


def extract_appointment_record(text: str) -> tuple[str, dict[str, str] | None]:
    """Extract an APPOINTMENT_RECORD JSON block from support_scheduler output."""
    match = _APPOINTMENT_MARKER.search(text)
    if not match:
        return text.strip(), None

    raw_json = match.group(1).strip()
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return text[: match.start()].strip(), None

    if not isinstance(parsed, dict):
        return text[: match.start()].strip(), None

    record = {
        "customer_name": str(parsed.get("customer_name") or parsed.get("name") or "").strip(),
        "contact": str(parsed.get("contact") or parsed.get("phone") or parsed.get("email") or "").strip(),
        "preferred_time": str(parsed.get("preferred_time") or parsed.get("time") or "").strip(),
        "topic": str(parsed.get("topic") or "").strip(),
    }
    clean_reply = text[: match.start()].strip()
    if not record["customer_name"] and not record["contact"]:
        return clean_reply, None
    return clean_reply, record


async def ensure_appointment_table() -> None:
    """Create the appointments table if it does not exist."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS appointments (
                    id UUID PRIMARY KEY,
                    conversation_id TEXT,
                    customer_name TEXT NOT NULL,
                    contact TEXT NOT NULL,
                    preferred_time TEXT NOT NULL DEFAULT '',
                    topic TEXT NOT NULL DEFAULT '',
                    source_message TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_appointments_status_created
                    ON appointments(status, created_at DESC);
                """
            )
        await conn.commit()


async def create_appointment(
    *,
    customer_name: str,
    contact: str,
    preferred_time: str = "",
    topic: str = "",
    conversation_id: str | None = None,
    source_message: str = "",
    status: str = "pending",
) -> dict[str, Any]:
    """Insert a new appointment record and return its serialized dict."""
    clean_status = status if status in VALID_APPOINTMENT_STATUSES else "pending"
    appt_id = str(uuid.uuid4())
    clean_name = customer_name.strip() or "Guest"
    clean_contact = contact.strip() or "Not provided"

    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO appointments (
                    id, conversation_id, customer_name, contact,
                    preferred_time, topic, source_message, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, conversation_id, customer_name, contact,
                          preferred_time, topic, source_message, status, created_at;
                """,
                (
                    appt_id,
                    conversation_id,
                    clean_name,
                    clean_contact,
                    preferred_time.strip(),
                    topic.strip(),
                    source_message.strip()[:500],
                    clean_status,
                ),
            )
            row = await cur.fetchone()
        await conn.commit()

    return _row_to_dict(row)


async def list_appointments(status: str | None = None) -> list[dict[str, Any]]:
    """List appointments ordered newest first, optionally filtered by status."""
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            if status and status in VALID_APPOINTMENT_STATUSES:
                await cur.execute(
                    """
                    SELECT id, conversation_id, customer_name, contact,
                           preferred_time, topic, source_message, status, created_at
                    FROM appointments
                    WHERE status = %s
                    ORDER BY created_at DESC;
                    """,
                    (status,),
                )
            else:
                await cur.execute(
                    """
                    SELECT id, conversation_id, customer_name, contact,
                           preferred_time, topic, source_message, status, created_at
                    FROM appointments
                    ORDER BY created_at DESC;
                    """
                )
            rows = await cur.fetchall()
    return [_row_to_dict(row) for row in rows]


async def get_appointment_summary() -> dict[str, int]:
    """Return aggregate appointment counts by status for the admin report."""
    summary = {"total": 0, "pending": 0, "confirmed": 0, "completed": 0, "cancelled": 0}
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT status, COUNT(*)::int
                FROM appointments
                GROUP BY status;
                """
            )
            rows = await cur.fetchall()
    for status, count in rows:
        summary["total"] += count
        if status in summary:
            summary[status] = count
    return summary


async def update_appointment_status(appointment_id: str, status: str) -> bool:
    """Update the status of an appointment; returns False if not found."""
    if status not in VALID_APPOINTMENT_STATUSES:
        raise ValueError(
            f"Invalid status '{status}'. Choose from: {', '.join(VALID_APPOINTMENT_STATUSES)}."
        )
    uuid.UUID(appointment_id)
    async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "UPDATE appointments SET status = %s WHERE id = %s;",
                (status, appointment_id),
            )
            updated = cur.rowcount > 0
        await conn.commit()
    return updated


def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": str(row[0]),
        "conversation_id": row[1],
        "customer_name": row[2],
        "contact": row[3],
        "preferred_time": row[4],
        "topic": row[5],
        "source_message": row[6],
        "status": row[7],
        "created_at": row[8].isoformat(),
    }

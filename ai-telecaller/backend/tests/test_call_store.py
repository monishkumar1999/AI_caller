"""Opt-in integration against an empty disposable PostgreSQL instance."""
import os
import unittest
import uuid
from unittest.mock import patch

import psycopg

from services import call_service, chat_store, telephony


@unittest.skipUnless(os.getenv("TELEPHONY_TEST_DATABASE_URL"), "No disposable database configured")
class CallStoreTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Scope all DDL and queries to a unique schema, even on a shared test instance.
        dsn = os.environ["TELEPHONY_TEST_DATABASE_URL"]
        schema = "phone_test_" + uuid.uuid4().hex
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            await conn.execute(f"CREATE SCHEMA {schema}")

        async def cleanup():
            async with await psycopg.AsyncConnection.connect(dsn) as conn:
                await conn.execute(f"DROP SCHEMA {schema} CASCADE")

        self.addAsyncCleanup(cleanup)
        self.enterContext(patch.dict(os.environ, {
            "DATABASE_URL": psycopg.conninfo.make_conninfo(dsn, options=f"-c search_path={schema}"),
            "TELEPHONY_PROVIDER": "plivo", "PLIVO_AUTH_ID": "example", "PLIVO_AUTH_TOKEN": "offline",
            "PLIVO_PHONE_NUMBER": "+12025550123", "PUBLIC_BASE_URL": "https://voice.example.org",
        }))
        await call_service.ensure_phone_calls_table()
        await chat_store.ensure_chat_tables()
        self.prepare = self.enterContext(patch.object(call_service, "prepare_outbound_greeting", return_value=b"ready"))
        self.addCleanup(call_service._outbound_audio.clear)

    async def test_inbound_retry_transcript_and_terminal_status(self):
        sid = str(uuid.uuid4())
        call_id = await call_service.register_inbound("plivo", sid, "+12025550124")
        await call_service.register_inbound("plivo", sid, "+12025550124")
        self.assertEqual(len(await call_service.list_phone_calls()), 1)
        for line in ("Hello", "வணக்கம்"):
            await call_service.update_phone_call_status(call_id=call_id, status="in-progress", transcript_line=line)
        await call_service.update_phone_call_status(call_id=call_id, status="completed")
        await call_service.update_phone_call_status(call_id=call_id, status="ringing")
        row = await call_service.get_phone_call(call_id)
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["transcript"], "Hello\nவணக்கம்")

    async def test_fast_callback_and_memory_restore(self):
        async def dial(call_id, to):
            self.prepare.assert_awaited_once()
            self.assertEqual(call_service.take_outbound_greeting(call_id), b"ready")
            self.assertIsNone(call_service.take_outbound_greeting(call_id))
            await call_service.update_phone_call_status(call_id=call_id, call_sid="call", status="in-progress")
            return "request"

        with patch.object(telephony.Plivo, "dial", side_effect=dial):
            row = await call_service.create_outbound_call(
                to_number="+12025550124", provider="groq", customer_name="Test",
            )
        self.assertEqual((row["call_sid"], row["status"], row["provider"]), ("call", "in-progress", "groq"))
        call_id = row["id"]
        with patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "offline")):
            greeting = await call_service.start_conversation(call_id, row, False)
            with patch.object(call_service.telecaller_graph, "ainvoke", return_value={"reply": "Welcome"}):
                await call_service.conversation_turn(call_id, row, "Hello")
        await call_service.update_phone_call_status(call_id=call_id, status="completed")
        history = await call_service._get_or_restore_history(call_id, row)
        self.assertEqual([msg["content"] for msg in history[-3:]], [greeting, "Hello", "Welcome"])
        call_service._CALL_HISTORIES.pop(call_id, None)

    async def test_callback_after_dial_timeout(self):
        with patch.object(telephony.Plivo, "dial", side_effect=telephony.UnconfirmedDial("timeout")) as dial:
            with self.assertRaises(telephony.UnconfirmedDial):
                await call_service.create_outbound_call(to_number="+12025550124")
            dial.assert_awaited_once()
        row, = await call_service.list_phone_calls()
        self.assertEqual(row["status"], "unknown")
        await call_service.update_phone_call_status(call_id=row["id"], status="in-progress", call_sid="actual")
        current = await call_service.get_phone_call(row["id"])
        self.assertEqual((current["status"], current["call_sid"]), ("in-progress", "actual"))

"""Automated tests for intent-aware routing, runtime identity separation, fallback, and termination."""
import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

import server
from services import call_service, call_stream
from services.intent_router import classify_intent


class ConversationalIntelligenceTests(unittest.IsolatedAsyncioTestCase):
    def test_intent_classification_all_16_categories(self):
        cfg = {
            "agent_identity": "Priya, AI Assistant",
            "company_name": "Sunrise Hospital",
            "company_description": "24/7 multispeciality healthcare centre in Chennai",
            "call_purpose": "health checkup camp invitation",
            "customer_name": "Karthik",
            "campaign_objective": "book preventive checkup appointments",
            "preferred_language": "Tamil",
        }
        cases = [
            ("வணக்கம்", "greeting", False),
            ("யாருங்க பேசுறது?", "agent_identity", False),
            ("Who is speaking?", "agent_identity", False),
            ("எந்த company?", "company_introduction", False),
            ("எதுக்கு call பண்ணீங்க?", "purpose_of_call", False),
            ("How are you?", "general_conversation", False),
            ("சரிங்க", "acknowledgement", False),
            ("What services do you offer?", "service_enquiry", True),
            ("விலை எவ்வளவு?", "pricing_enquiry", True),
            ("Interested, tell me more", "customer_interest", True),
            ("Not interested", "customer_rejection", False),
            ("I want to book an appointment tomorrow", "appointment_request", True),
            ("அப்புறம் கால் பண்ணுங்க", "callback_request", False),
            ("Talk to human manager", "human_assistance", False),
            ("Call cut பண்ணுங்க", "end_call", False),
            ("இனிமே கால் பண்ணாதீங்க", "do_not_call", False),
            ("ம்ம் சரி பாக்கலாம்", "unknown_intent", False),
        ]
        for utterance, expected_intent, expected_rag in cases:
            decision = classify_intent(utterance, runtime_config=cfg)
            self.assertEqual(decision.intent, expected_intent, f"Failed for {utterance!r}")
            self.assertEqual(decision.use_rag, expected_rag, f"RAG mismatch for {utterance!r}")

    async def test_identity_question_skips_rag_and_uses_runtime_config(self):
        call_id = "11111111-1111-4111-8111-111111111111"
        record = {
            "id": call_id,
            "call_sid": "sid-1",
            "to_number": "+919876543210",
            "customer_name": "Arun",
            "purpose": "car periodic service reminder",
            "company_name": "Apex Auto Care",
            "company_description": "Authorized automobile service centre",
            "agent_identity": "Meera, AI Service Advisor",
            "voice": "koyal:ta-IN-priya",
        }
        seen = {}

        async def fake_tokens(**kwargs):
            seen.update(kwargs)
            yield "நான் Apex Auto Care-ல இருந்து பேசுற Meera, உங்க car service reminder பத்தி கால் பண்ணேன்."

        self.addCleanup(call_service._CALL_HISTORIES.pop, call_id, None)
        with (
            patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")),
            patch.object(call_service, "update_phone_call_status", AsyncMock()),
            patch.object(call_service, "add_call_usage", AsyncMock()),
            patch.object(call_service.chat_store, "get_conversation", AsyncMock(return_value=None)),
            patch.object(call_service.chat_store, "save_user_turn", AsyncMock()),
            patch.object(call_service.chat_store, "save_assistant_turn", AsyncMock()),
            patch("agents.base.stream_chat_tokens", fake_tokens),
            patch("graph.workflow.lookup_knowledge_base", AsyncMock(return_value=[])) as rag_lookup,
        ):
            await call_service.start_conversation(call_id, record, False)
            reply = await call_service.conversation_turn(call_id, record, "யாருங்க பேசுறது?")

        rag_lookup.assert_not_called()
        self.assertIn("Apex Auto Care", seen["system_prompt"])
        self.assertIn("Meera, AI Service Advisor", seen["system_prompt"])
        self.assertIn("car periodic service reminder", seen["system_prompt"])
        self.assertIn("Apex Auto Care", reply)

    async def test_service_enquiry_with_empty_rag_still_keeps_runtime_config(self):
        call_id = "22222222-2222-4222-8222-222222222222"
        record = {
            "id": call_id,
            "call_sid": "sid-2",
            "to_number": "+919876543210",
            "customer_name": "Divya",
            "purpose": "hotel room booking",
            "company_name": "Palm Grove Hotel",
            "company_description": "Boutique beachfront hotel in Mahabalipuram",
            "voice": "en-US-JennyNeural",
        }
        seen = {}

        async def fake_tokens(**kwargs):
            seen.update(kwargs)
            yield "We are Palm Grove Hotel in Mahabalipuram; let me connect you with our desk for room rates."

        self.addCleanup(call_service._CALL_HISTORIES.pop, call_id, None)
        with (
            patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")),
            patch.object(call_service, "update_phone_call_status", AsyncMock()),
            patch.object(call_service, "add_call_usage", AsyncMock()),
            patch.object(call_service.chat_store, "get_conversation", AsyncMock(return_value=None)),
            patch.object(call_service.chat_store, "save_user_turn", AsyncMock()),
            patch.object(call_service.chat_store, "save_assistant_turn", AsyncMock()),
            patch("agents.base.stream_chat_tokens", fake_tokens),
            patch("graph.workflow.lookup_knowledge_base", AsyncMock(return_value=[])) as rag_lookup,
        ):
            await call_service.start_conversation(call_id, record, True)
            reply = await call_service.conversation_turn(call_id, record, "What services and room rates do you have?")

        rag_lookup.assert_awaited_once()
        self.assertIn("Palm Grove Hotel", seen["system_prompt"])
        self.assertIn("Agent Runtime Configuration", seen["system_prompt"])
        self.assertNotIn("No company facts available.", seen["system_prompt"])
        self.assertIn("Palm Grove Hotel", reply)

    async def test_conversation_history_preserved_across_turns(self):
        call_id = "33333333-3333-4333-8333-333333333333"
        record = {
            "id": call_id,
            "call_sid": "sid-3",
            "to_number": "+919876543210",
            "customer_name": "Suresh",
            "purpose": "dental checkup",
            "company_name": "Care Dental Clinic",
            "voice": "en-US-JennyNeural",
        }
        histories_seen = []

        async def fake_tokens(**kwargs):
            histories_seen.append(list(kwargs["history"]))
            yield "Got it, continuing."

        self.addCleanup(call_service._CALL_HISTORIES.pop, call_id, None)
        with (
            patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")),
            patch.object(call_service, "update_phone_call_status", AsyncMock()),
            patch.object(call_service, "add_call_usage", AsyncMock()),
            patch.object(call_service.chat_store, "get_conversation", AsyncMock(return_value=None)),
            patch.object(call_service.chat_store, "save_user_turn", AsyncMock()),
            patch.object(call_service.chat_store, "save_assistant_turn", AsyncMock()),
            patch("agents.base.stream_chat_tokens", fake_tokens),
            patch("graph.workflow.lookup_knowledge_base", AsyncMock(return_value=[])),
        ):
            await call_service.start_conversation(call_id, record, False)
            await call_service.conversation_turn(call_id, record, "Who is calling?")
            await call_service.conversation_turn(call_id, record, "Okay, tell me more")

        self.assertEqual(len(histories_seen), 2)
        self.assertTrue(any(m["content"] == "Who is calling?" for m in histories_seen[1]))

    async def test_end_call_and_do_not_call_trigger_hangup(self):
        call_id = "44444444-4444-4444-8444-444444444444"
        record = {
            "id": call_id,
            "call_sid": "sid-4",
            "to_number": "+919876543210",
            "customer_name": "Bala",
            "purpose": "follow up",
            "voice": "koyal:ta-IN-priya",
        }
        self.addCleanup(call_service._CALL_HISTORIES.pop, call_id, None)
        with (
            patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")),
            patch.object(call_service, "update_phone_call_status", AsyncMock()),
            patch.object(call_service, "mark_do_not_call", AsyncMock()) as dnc_mock,
            patch.object(call_service.chat_store, "get_conversation", AsyncMock(return_value=None)),
        ):
            reply = await call_service.conversation_turn(call_id, record, "இனிமே கால் பண்ணாதீங்க")
            self.assertIn("கால் பண்ண மாட்டோம்", reply)
            await asyncio.sleep(0)
            dnc_mock.assert_awaited_once_with(call_id)
            self.assertTrue(call_service.is_goodbye("Call cut பண்ணுங்க"))

    async def test_stream_hangup_called_on_goodbye_and_interruption_cancels_stale_speak(self):
        socket = AsyncMock()
        carrier = MagicMock()
        carrier.name = "plivo"
        carrier.hangup = AsyncMock(return_value=True)
        record = {"id": "55555555-5555-4555-8555-555555555555", "call_sid": "sid-5", "voice": "en-US-JennyNeural"}
        stream = call_stream.CallStream(socket, carrier, record)
        stream.stream = "s1"

        # Verify interruption increments generation so stale speak is skipped.
        await stream.interrupt()
        self.assertEqual(stream.generation, 1)
        await stream.speak("stale reply", generation=0)
        self.assertIsNone(stream.playback)

        # Verify converse calls carrier.hangup after goodbye message finishes.
        await stream.turns.put((1, np.zeros(160, dtype=np.int16)))
        with (
            patch.object(call_service, "start_conversation", AsyncMock(return_value="Hello")),
            patch.object(call_service, "greeting_text", return_value="Hello"),
            patch.object(call_service, "call_language", return_value="en"),
            patch.object(call_stream, "transcribe_audio", AsyncMock(return_value=("Call cut பண்ணுங்க", "sarvam"))),
            patch.object(call_service, "conversation_turn", AsyncMock(return_value="Goodbye!")),
            patch.object(stream, "speak", AsyncMock()) as speak_mock,
        ):
            await stream.converse()
        self.assertEqual(speak_mock.await_count, 2)
        carrier.hangup.assert_awaited_once_with("sid-5")

    async def test_inbound_answer_webhook_succeeds_without_unbound_record(self):
        fake_carrier = MagicMock()
        fake_carrier.name = "plivo"
        fake_carrier.call_key = "CallUUID"
        fake_carrier.verify.return_value = True
        fake_carrier.stream_xml.return_value = "<Response><Stream /></Response>"
        with (
            patch("server.telephony.configuration", return_value=(fake_carrier, {})),
            patch("server.call_service.register_inbound", AsyncMock(return_value="66666666-6666-4666-8666-666666666666")),
            patch("server.plivo_voice_service.use_plivo_getinput", return_value=False),
        ):
            client = TestClient(server.app, raise_server_exceptions=False)
            resp = client.post(
                "/api/calls/plivo/answer",
                data={"CallUUID": "sid-in-1", "Direction": "inbound", "From": "+919876543210"},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("<Stream", resp.text)


if __name__ == "__main__":
    unittest.main()

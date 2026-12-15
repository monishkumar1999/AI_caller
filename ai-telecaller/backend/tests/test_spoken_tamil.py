"""Tamil phone answers, retrieval and routing without network access."""
import os
import unittest
from unittest.mock import patch

from graph.workflow import retrieve_context_node
from services import call_service, spoken_tamil


RECORD = {"voice": "koyal:ta-nandhini"}


class SpokenTamilTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(call_service._CALL_HISTORIES, clear=True))
        self.enterContext(patch.dict(os.environ, {
            "LLM_PROVIDER": "openrouter", "LLM_MODEL": "chat-model",
            "OPENROUTER_API_KEY": "mock", "GROQ_API_KEY": "mock-groq",
        }, clear=True))

    def test_tamil_call_honors_chat_model_and_explicit_choice(self):
        self.assertEqual(call_service._resolve_call_llm(RECORD), ("openrouter", "chat-model", "mock"))
        record = dict(RECORD, provider="openrouter", model="selected-model")
        self.assertEqual(call_service._resolve_call_llm(record), ("openrouter", "selected-model", "mock"))
        self.assertNotIn(spoken_tamil.STYLE, call_service._telecaller_system_hint("", "", {"voice": "koyal:en-nisha"}))

    def test_spoken_word_boundaries_and_values(self):
        self.assertNotIn("[service]", spoken_tamil.spoken_reply("எங்க டீம் [service] பண்றாங்க."))
        self.assertEqual(spoken_tamil.spoken_reply("DevOps lead: Priya."), "Priya தான் எங்க DevOps lead.")
        self.assertEqual(spoken_tamil.spoken_reply("மாசம் Rs. 250 ரூபாய்."), "மாசம் 250 ரூபாய்.")
        self.assertEqual(spoken_tamil.spoken_reply("நீங்கள் எப்போது வர விரும்புகிறீர்கள்?"),
                         "நீங்க எப்போ வர விரும்புறீங்க?")
        self.assertEqual(spoken_tamil.spoken_reply("உங்கள் CRM Pro ₹1,250. உள்ளதா?"),
                         "உங்க CRM Pro ₹1,250. உள்ளதா?")

    def test_product_followup_and_subject_change(self):
        self.assertEqual(spoken_tamil.search_query("அது எவ்ளோ?", "சிஆர்எம் பத்தி சொல்லுங்க"), "CRM")
        self.assertEqual(spoken_tamil.search_query("ஈ ஆர் பி பத்தி சொல்லுங்க", "CRM"), "ERP")
        self.assertEqual(spoken_tamil.search_query("Who is your DevOps lead?"), "")

    def test_answer_services_as_the_company(self):
        answer = spoken_tamil.spoken_reply(
            "எங்களுக்கு website development மற்றும் mobile app development பண்றீங்க.",
            "உங்க கம்பெனி என்னென்ன சர்வீஸ் பண்றீங்க",
        )
        self.assertEqual(answer, "நாங்க website development, mobile app development பண்றோம்.")

    def test_booking_details_and_change_of_topic(self):
        history = [{"role": "user", "content": "டெமோ புக் பண்ணணும்"},
                   {"role": "user", "content": "நாளைக்கு காலை பத்து மணி"}]
        self.assertEqual(spoken_tamil.phone_agent("என் பெயர் குமார்", history), "support_scheduler")
        self.assertEqual(spoken_tamil.phone_agent("உங்க ஆபீஸ் எங்க இருக்கு", history), "rag_researcher")
        self.assertEqual(spoken_tamil.phone_agent("CRM விலை என்ன?", history), "rag_researcher")
        self.assertEqual(spoken_tamil.phone_agent("Who is the DevOps lead?", history), "rag_researcher")

    async def test_phone_greeting_and_audio_check_skip_search_and_model(self):
        with patch("graph.workflow.lookup_knowledge_base") as lookup, patch("agents.base.stream_chat_tokens") as llm:
            answer = await call_service.conversation_turn("", RECORD, "நான் பேசுவது கேட்கிறேன் அல்லவா?")
            self.assertEqual(answer, "ஆமாங்க, நல்லா கேட்குது. சொல்லுங்க.")
            self.assertIn("சொல்லுங்க", await call_service.conversation_turn("", RECORD, "வணக்கம்."))
            lookup.assert_not_called()
            llm.assert_not_called()

    async def test_phone_retrieval_preserves_original_question(self):
        seen = {}
        async def tokens(**kwargs):
            seen.update(kwargs)
            yield "பிரியா தான் எங்கள் DevOps lead."

        question = "வணக்கம், உங்க டெவ்ஆப்ஸ் லீட் யாரு?"
        with patch("graph.workflow.lookup_knowledge_base", return_value=["DevOps lead is Priya"]) as lookup, \
                patch("agents.base.stream_chat_tokens", tokens):
            answer = await call_service.conversation_turn("", RECORD, question)
        lookup.assert_awaited_once_with("DevOps team lead", k=8)
        self.assertEqual(seen["user_message"], question)
        self.assertIn("DevOps lead is Priya", seen["system_prompt"])
        self.assertIn(spoken_tamil.STYLE, seen["system_prompt"])
        self.assertEqual(answer, "பிரியா தான் எங்க DevOps lead.")

    async def test_chat_search_unchanged(self):
        with patch("graph.workflow.lookup_knowledge_base", return_value=[]) as lookup:
            await retrieve_context_node({"user_message": "சிஆர்எம்", "top_k": 3})
        lookup.assert_awaited_once_with("சிஆர்எம்", k=3)

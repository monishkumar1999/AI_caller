"""Regression checks for noisy Tamil questions on a phone call."""
import unittest
from unittest.mock import patch

from services import call_service, spoken_tamil, tamil_company


VOICE = {"voice": "koyal:ta-nandhini"}
WHERE = "வக்கண்ட மக் எங்க இருக்கு"
WHO = "இதுல யாருட் யாரு இந்த கம்பெனி ல"
DOC = (
    "\x7f Address: 55, Kamala Nehru Nagar, 2nd Street, Choolaimedu, Chennai - 600094, Tamil Nadu, India\n"
    "Phone: 044-00000000\nWhatsApp: +91 00000 00000\nCIN: SAMPLE\n"
    "\x7f Priya - Managing Director\nRavi - Lead, DevOps\n"
)


class TamilCompanyTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_call_then_clarify_role(self):
        self.enterContext(patch.dict(call_service._CALL_HISTORIES, clear=True))
        self.enterContext(patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")))
        lookup = self.enterContext(patch("graph.workflow.lookup_knowledge_base", return_value=[DOC]))
        llm = self.enterContext(patch("agents.base.stream_chat_tokens"))
        reply = await call_service.conversation_turn("", VOICE, WHERE)
        self.assertEqual(reply, "எங்க ஆபீஸ் சென்னை சூளைமேடுல இருக்கு. கமலா நேரு நகர், ரெண்டாவது தெரு, டோர் நம்பர் 55.")
        self.assertEqual(await call_service.conversation_turn("", VOICE, WHO), tamil_company.CLARIFY)
        lookup.assert_awaited_once_with("office address location", k=8)
        reply = await call_service.conversation_turn("", VOICE, "நடத்துறவங்க")
        self.assertEqual(reply, "Priya தான் எங்க மேனேஜிங் டைரக்டர்.")
        self.assertEqual(lookup.await_count, 2)
        llm.assert_not_called()

    def test_current_source_is_required(self):
        self.assertEqual(tamil_company.answer(WHERE, []), tamil_company.MISSING)
        self.assertEqual(tamil_company.answer(WHERE, ["Phone: 0000"]), tamil_company.MISSING)
        moved = "Address: 19, Park Road, Chennai - 600001 Phone: 1234567890"
        reply = tamil_company.answer("உங்க ஆபீஸ் எங்க இருக்கு", [moved])
        self.assertEqual(reply, "எங்க ஆபீஸ் அட்ரஸ், 19, Park Road, சென்னை.")

    def test_location_variants_and_compound_queries(self):
        for query in ("மிக் அண்ட் மேக் எங்க இருக்கு", "உங்க கம்பெனி எங்க இருக்கு", "உங்க அட்ரஸ் சொல்லுங்க"):
            self.assertEqual(tamil_company.question(query), tamil_company.LOCATION, query)
        for query in ("எங்க இருக்கு", "CRM எங்க இருக்கு", "எங்க ஆபீஸ் டைமிங் என்ன",
                      "உங்க ஆபீஸ் அட்ரஸ் மெயில் பண்ணுங்க", "ஆபீஸ் அட்ரஸ் போன் நம்பர் சொல்லுங்க",
                      "உங்க டெவ்ஆப்ஸ் லீட் யாரு", "Where is your office?"):
            self.assertIsNone(tamil_company.question(query), query)

    def test_owner_and_team_are_distinct(self):
        for query in ("ஓனர் யாரு", "நிறுவனர் யார்", "உங்க சிஈஓ யார்"):
            self.assertEqual(tamil_company.answer(query, [DOC]), tamil_company.MISSING)
        self.assertIn("Asha", tamil_company.answer("ஓனர் யாரு", [DOC, "Owner: Asha"]))
        team = tamil_company.answer("டீம்ல யாரெல்லாம் இருக்காங்க", [DOC])
        self.assertIn("Priya", team)
        self.assertIn("Ravi", team)
        self.assertNotIn("CIN", team)

    def test_mixed_scripts_and_unrequested_directory_details(self):
        for broken in ("எங்களின் कार्यालयம்", "எங்களை அழைக்க만்க."):
            self.assertEqual(spoken_tamil.spoken_reply(broken, "உங்க கம்பெனி பத்தி சொல்லுங்க"), tamil_company.MISSING)
        extra = "நாங்க ஆப் பண்றோம். தொடர்பு எண்: 1234567890 CIN: SAMPLE"
        self.assertEqual(spoken_tamil.spoken_reply(extra, "என்ன சேவை பண்றீங்க?"), "நாங்க ஆப் பண்றோம்.")
        self.assertIn("1234567890", spoken_tamil.spoken_reply(extra, "உங்க போன் நம்பர் என்ன?"))

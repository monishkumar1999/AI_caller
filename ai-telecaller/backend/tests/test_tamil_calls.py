"""Regression checks for short, garbled and code-mixed Tamil calls."""
import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from services import call_audio, call_service, call_stream, indic_tamil, telephony, voice_service


RECORD = {"id": "offline", "call_sid": "test", "voice": "koyal:ta-nandhini"}


class TamilCallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GROQ_API_KEY": "mock"}, clear=True))

    def test_preserves_onset_and_short_answers(self):
        quiet = b"\xff" * 160
        lead = call_audio._pcm16_to_ulaw(np.full(160, 95, dtype=np.int16))
        speech = b"\x90" * 160
        buf = call_stream.SpeechBuffer(800)
        events = list(buf.feed(lead * 12 + speech * 8 + quiet * 30))
        self.assertEqual(events, [("speech", None)])
        kind, data = next(buf.feed(quiet * 10))
        self.assertEqual(kind, "turn")
        self.assertEqual(len(data), (10 + 8 + 40) * 160)
        self.assertTrue(np.all(data[:1600] > 0))

    async def test_noise_stays_local(self):
        noise = np.random.default_rng(3).normal(0, 280, 10000).astype(np.int16)
        wav = call_audio._pcm16_8k_to_wav_bytes(noise)
        with patch.object(voice_service, "_transcribe_with_groq") as stt:
            self.assertEqual(await voice_service.transcribe_audio(wav, "call.wav", "ta", phone=True),
                             ("", "silence"))
            stt.assert_not_awaited()

    def test_delayed_echo_cannot_interrupt_or_form_caller_turn(self):
        rng = np.random.default_rng(5)
        buf = call_stream.SpeechBuffer()
        audio = rng.normal(0, 3000, 6400).astype(np.int16)
        buf.remember_playback(call_audio._pcm16_to_ulaw(audio))
        echo = audio[437:437 + 3200] * 0.35 + rng.normal(0, 120, 3200)
        silence = b"\xff" * (160 * 30)
        events = list(buf.feed(call_audio._pcm16_to_ulaw(echo.astype(np.int16)) + silence))
        self.assertEqual(events, [])
        independent = rng.normal(0, 3000, 3200).astype(np.int16)
        events = list(buf.feed(call_audio._pcm16_to_ulaw(independent) + silence))
        self.assertEqual([kind for kind, _ in events], ["speech", "turn"])

    def test_ctc_collapses_duplicates_and_rejects_blank_or_uncertain(self):
        scores = np.full((6, 257), -15., dtype=np.float32)
        scores[np.arange(6), [1, 1, 256, 1, 2, 256]] = -0.01
        vocab = {1: "▁சரி", 2: "ங்க"}
        self.assertEqual(indic_tamil.decode(scores, vocab), "சரி சரிங்க")
        self.assertEqual(indic_tamil.decode(scores - 2, vocab), "")
        scores[:, 256] = 0
        self.assertEqual(indic_tamil.decode(scores, vocab), "")

    async def test_tamil_local_provider_no_network_or_silent_fallback(self):
        os.environ["CALL_TAMIL_STT_PROVIDER"] = "indicconformer"
        wav = call_audio._pcm16_8k_to_wav_bytes(np.zeros(8000, dtype=np.int16))
        with patch.object(voice_service, "_transcribe_with_groq") as external, \
                patch.object(indic_tamil, "transcribe", side_effect=["நான் ரவி பேசுறேன்", ""]) as local:
            self.assertEqual(await voice_service.transcribe_audio(wav, "call.wav", "ta", phone=True), ("", "silence"))
            local.assert_not_called()
            with patch.object(voice_service, "_call_has_speech", return_value=True):
                self.assertEqual(await voice_service.transcribe_audio(wav, "call.wav", "ta", phone=True),
                                 ("நான் ரவி பேசுறேன்", "indicconformer"))
                self.assertEqual(local.call_args.args[0].shape, (16000,))
                self.assertEqual(await voice_service.transcribe_audio(wav, "call.wav", "ta", phone=True),
                                 ("", "silence"))
            external.assert_not_awaited()

    async def test_silence_and_empty_results_do_not_create_phantom_callers(self):
        carrier = telephony.Plivo("a", "b", "c", "https://example.org")
        session = call_stream.CallStream(AsyncMock(), carrier, RECORD)
        session.speak = AsyncMock()
        for _ in range(3):
            session.turns.put_nowait((0, np.zeros(1600, dtype=np.int16)))
        results = [("", "silence"), ("", "indicconformer"), ("சரி பாய்", "indicconformer")]
        with patch.object(call_service, "start_conversation"), patch.object(call_service, "ask_again") as repeat, \
                patch.object(call_stream, "transcribe_audio", side_effect=results), \
                patch.object(call_service, "conversation_turn", return_value="சரி") as turn:
            await asyncio.wait_for(session.converse(), 2)
        repeat.assert_not_awaited()
        turn.assert_awaited_once_with("offline", RECORD, "சரி பாய்")

    async def test_confidence_and_model(self):
        with patch.object(voice_service, "AsyncOpenAI") as api:
            create = AsyncMock()
            api.return_value.__aenter__.return_value.audio.transcriptions.create = create
            segment = SimpleNamespace(text="வணக்கம்", avg_logprob=-0.2, compression_ratio=1.2, no_speech_prob=0.08)
            create.return_value = SimpleNamespace(text=segment.text, segments=[segment])
            transcribe = voice_service._transcribe_with_groq
            self.assertEqual(await transcribe(b"sample", "call.wav", "ta", True), segment.text)
            self.assertEqual(create.await_args.kwargs["model"], "whisper-large-v3")
            self.assertEqual(create.await_args.kwargs["language"], "ta")
            self.assertEqual(create.await_args.kwargs["response_format"], "verbose_json")
            segment.avg_logprob = -1.35
            self.assertEqual(await transcribe(b"sample", "call.wav", "ta", True), "")
            segment.avg_logprob, segment.no_speech_prob = -0.8, 0.92
            self.assertEqual(await transcribe(b"sample", "call.wav", "ta", True), "")
            self.assertEqual(await transcribe(b"sample", "web.webm"), segment.text)
            self.assertEqual(create.await_args.kwargs["model"], "whisper-large-v3-turbo")

    def test_tamil_framing(self):
        for bad in ("", "நான் நான் நான் நான்", "நான்திருக்கிறேன்", "நான் பிருகிறேன்",
                    "நான் வருக்கிறேன்", "நான் விடம்", "நான் விடும் வார்த்தும் வாருத்தும்",
                    "நான் வார்க்கிறேன்", "하루, 일으키야, 일리야."):
            with self.subTest(text=bad):
                self.assertTrue(call_service.unclear_turn(bad, RECORD))
        for good in ("வணக்கம்.", "ஆமா", "சரி", "நான்கு", "நான் ரவி பேசுறேன்", "நான் வருகிறேன்",
                     "நாளைக்கு ஒரு demo வேணும்", "okay okay", "9 9 9"):
            self.assertFalse(call_service.unclear_turn(good, RECORD), good)
        self.assertFalse(call_service.is_goodbye("don't hang up"))
        self.assertFalse(call_service.is_goodbye("போதும் என்று நான் சொல்லவில்லை"))
        self.assertTrue(call_service.is_goodbye("சரி, பாய்!"))
        self.assertTrue(call_service.is_goodbye("okay bye"))
        self.assertIn("சரி", call_service._check_tamil_reply("okay okay", "Great!", RECORD))
        self.assertIn("சொல்ல", call_service._check_tamil_reply("அம்மா", "மீண்டும் சந்திப்போம்!", RECORD))

    async def test_unclear_never_reaches_agent_then_recovers(self):
        carrier = telephony.Plivo("a", "b", "c", "https://example.org")
        session = call_stream.CallStream(AsyncMock(), carrier, RECORD)
        session.speak = AsyncMock()
        for _ in range(4):
            session.turns.put_nowait((0, np.zeros(1600, dtype=np.int16)))
        utterances = ["நான் நான் நான் நான்", "하루, 일으키야, 일리야.", "நாளைக்கு demo வேணும்", "சரி பாய்"]
        with patch.object(call_service, "start_conversation"), patch.object(call_service, "update_phone_call_status"), \
                patch.object(call_stream, "transcribe_audio", side_effect=[(x, "groq") for x in utterances]), \
                patch.object(call_service, "conversation_turn", return_value="சரி") as turn:
            await asyncio.wait_for(session.converse(), 2)
        self.assertEqual([c.args[2] for c in turn.await_args_list], utterances[-2:])
        self.assertNotEqual(session.speak.await_args_list[1].args[0], session.speak.await_args_list[2].args[0])

    async def test_fixed_tamil_greeting(self):
        with patch.object(call_service, "_resolve_call_llm", side_effect=AssertionError):
            await call_service.ensure_language_phrases(RECORD)
        self.assertIn("உங்களுக்கு என்ன உதவி வேணும்", call_service.greeting_text(RECORD, True))

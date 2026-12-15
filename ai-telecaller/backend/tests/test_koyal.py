"""Koyal request, playback and error handling without any billable requests."""
import asyncio
import base64
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np

import server
from services import call_audio, call_service, call_stream, koyal, telephony, voice_service


class KoyalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "PLIVO_AUTH_ID": "testaccount", "PLIVO_AUTH_TOKEN": "testtoken",
            "TTS_VOICE": "koyal:ta-nandhini",
        }, clear=True))
        self.enterContext(patch.dict(call_service._default_audio, clear=True))
        self.requests = []
        self.response = httpx.Response(200, content=b"\x90" * 917)

        def handler(request):
            self.requests.append(request)
            return self.response

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.enterContext(patch.object(koyal.httpx, "AsyncClient", return_value=client))

    async def test_catalog_language_and_preview(self):
        catalog = await server.list_voices()
        self.assertEqual(catalog["default_voice"], "koyal:ta-nandhini")
        self.assertIn("koyal:ta-kathir", [v["id"] for v in catalog["voices"]])
        self.assertEqual(call_service.call_language(), "ta")
        self.assertEqual(call_service.call_language({"voice": "koyal:en-nisha"}), "en")
        self.assertEqual(voice_service.voice_for_text("How can I help?", "koyal:ta-kathir"), "koyal:en-aarav")
        self.assertEqual(voice_service.voice_for_text("நாளைக்கு demo?", "koyal:en-nisha"), "koyal:ta-nandhini")
        self.assertEqual(voice_service.voice_for_text("1234", "koyal:ta-kathir"), "koyal:ta-kathir")
        self.assertEqual(voice_service.voice_for_text("வணக்கம்", "ta-IN-PallaviNeural"), "ta-IN-PallaviNeural")
        self.response = httpx.Response(200, content=b"mp3", headers={"Content-Type": "audio/mpeg"})
        result = await server.text_to_speech(server.TTSRequest(text="வணக்கம்", voice="koyal:ta-kathir"))
        self.assertEqual((result.body, result.media_type), (b"mp3", "audio/mpeg"))
        request, = self.requests
        self.assertEqual(str(request.url), "https://api.plivo.com/v1/Account/testaccount/TTS/")
        self.assertEqual(request.headers["authorization"], "Basic " + base64.b64encode(b"testaccount:testtoken").decode())
        self.assertEqual(json.loads(request.content), {
            "model_id": "koyal-v1", "language": "ta", "voice_id": "4YwYWODqig98puWmLYRz",
            "text": "வணக்கம்", "output_format": {"encoding": "mp3", "container": "mp3", "sample_rate": 24000},
        })

    async def test_cached_phone_greeting_preserves_raw_audio(self):
        self.response = httpx.Response(200, content=b"\xff" * 500 + b"\x90" * 700)
        with patch.object(call_service, "ensure_language_phrases"):
            data = await call_service.default_greeting(True)
            self.assertEqual(await call_service.default_greeting(True), data)
        self.assertEqual(data, b"\xff" * 320 + b"\x90" * 700)
        request, = self.requests
        body = json.loads(request.content)
        self.assertEqual(body["pace"], 1.04)
        self.assertEqual(body["voice_id"], "wDPugzmr5HSlFv9MaXk0")
        self.assertEqual(body["output_format"], {"encoding": "pcm_mulaw", "container": "raw", "sample_rate": 8000})
        self.assertIn("வணக்கம்", body["text"])

    async def test_tamil_phone_pace_override(self):
        with patch.dict(os.environ, {"KOYAL_TAMIL_PACE": "0.97"}):
            await koyal.synthesize("சொல்லுங்க", "koyal:ta-nandhini", phone=True)
        self.assertEqual(json.loads(self.requests[0].content)["pace"], 0.97)

    async def test_english_phone_uses_default_voice_speed(self):
        await koyal.synthesize("Hello", "koyal:en-nisha", phone=True)
        self.assertNotIn("pace", json.loads(self.requests[0].content))

    def session(self):
        carrier = telephony.Plivo("a", "b", "c", "https://example.org")
        return call_stream.CallStream(AsyncMock(), carrier, {"id": "test", "call_sid": "sid"})

    async def test_phone_audio_preserves_partial_last_packet_and_checkpoint(self):
        session = self.session()
        messages = []
        async def send(msg):
            messages.append(msg)
            if msg["event"] == "checkpoint":
                session.drained.set()
        session.socket.send_json.side_effect = send
        await session.play("நாளைக்கு demo வைக்கலாமா?")
        self.assertEqual([m["event"] for m in messages], ["playAudio", "playAudio", "checkpoint"])
        packets = [base64.b64decode(m["media"]["payload"]) for m in messages[:2]]
        self.assertEqual(packets, [b"\x90" * 800, b"\x90" * 117])
        self.assertEqual(json.loads(self.requests[0].content)["language"], "ta")

    async def test_barge_in_closes_unfinished_http_response(self):
        closed = asyncio.Event()
        sent = asyncio.Event()
        class SlowSpeech(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"\x90" * 800
                await asyncio.Event().wait()
            async def aclose(self):
                closed.set()
        self.response = httpx.Response(200, stream=SlowSpeech())
        session = self.session()
        session.socket.send_json.side_effect = lambda msg: sent.set()
        task = asyncio.create_task(session.speak("வணக்கம்", 0))
        await asyncio.wait_for(sent.wait(), 2)
        await session.interrupt()
        await asyncio.wait_for(task, 2)
        self.assertTrue(closed.is_set())
        self.assertEqual(session.socket.send_json.await_args.args[0]["event"], "clearAudio")

    async def test_provider_error_is_sanitized_and_never_dials(self):
        self.response = httpx.Response(403, json={"error": "private data"})
        os.environ.update(PLIVO_PHONE_NUMBER="+12025550123", PUBLIC_BASE_URL="https://example.org")
        with patch.object(call_service, "ensure_language_phrases"), patch.object(telephony.Plivo, "dial") as dial:
            with self.assertRaisesRegex(ValueError, "No call was placed"):
                await call_service.create_outbound_call(to_number="+12025550124")
        dial.assert_not_awaited()
        self.assertEqual(len(self.requests), 1)

    async def test_missing_credentials_and_invalid_voice_do_not_send(self):
        os.environ.pop("PLIVO_AUTH_TOKEN")
        for key in ("koyal:ta-nandhini", "koyal:unknown"):
            with self.assertRaises(koyal.KoyalError):
                await voice_service.synthesize_speech("வணக்கம்", key)
        self.assertEqual(self.requests, [])

    def test_legacy_playback_still_normalizes(self):
        wav = call_audio._pcm16_8k_to_wav_bytes(np.full(800, 1000, dtype=np.int16))
        data = call_audio._audio_bytes_to_ulaw_8k(wav, normalize=True)
        self.assertGreater(call_audio._ulaw_to_pcm16(data).max(), 26000)

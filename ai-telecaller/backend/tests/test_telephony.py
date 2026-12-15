"""Offline carrier contract tests. No lifespan, production credentials or external requests."""
import asyncio
import base64
import hmac
import io
import json
import os
import unittest
import uuid
import wave
from unittest.mock import AsyncMock, patch
from xml.etree import ElementTree as ET

import httpx
import av
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server
from services import call_audio, call_service, call_stream, telephony


BASE = "https://voice.example.org"
ENV = {
    "PLIVO_AUTH_ID": "testaccount",
    "PLIVO_AUTH_TOKEN": "offline-test",
    "PLIVO_PHONE_NUMBER": "+12025550123",
    "PUBLIC_BASE_URL": BASE,
}
ID = str(uuid.uuid4())
SID = str(uuid.uuid4())
RECORD = {"id": ID, "call_sid": SID, "status": "in-progress", "customer_name": "Test",
          "purpose": "", "voice": "ta-IN-PallaviNeural", "context_mode": "low", "provider": "groq"}
START = {"event": "start", "start": {"callId": SID, "streamId": "s1",
         "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}}
SPEECH = b"\x90" * 160
QUIET = b"\xff" * 160


def signature(path, fields=None):
    # Independent V3 fixture, including the different separators with/without a query.
    uri = BASE + path
    if fields is None:
        uri = uri.replace("https:", "wss:")
    elif fields:
        uri += "." if "?" in path else "?"
        uri += "".join(key + str(fields[key]) for key in sorted(fields))
    digest = hmac.digest(b"offline-test", (uri + ".nonce").encode(), "sha256")
    return {"X-Plivo-Signature-V3": base64.b64encode(digest).decode(),
            "X-Plivo-Signature-V3-Nonce": "nonce"}


def media(data):
    return {"event": "media", "streamId": "s1",
            "media": {"track": "inbound", "payload": base64.b64encode(data).decode()}}


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV, clear=True))
        self.enterContext(patch.dict(call_service._default_audio, clear=True))
        self.enterContext(patch.dict(call_service._outbound_audio, clear=True))

    async def test_prepared_greetings_play_before_history_is_ready(self):
        carrier, _ = telephony.configuration()
        pcm = np.concatenate([np.zeros(2000), np.full(800, 1800)]).astype(np.int16)
        wav = call_audio._pcm16_8k_to_wav_bytes(pcm)
        synth = self.enterContext(patch.object(call_service, "synthesize_speech", return_value=(wav, "audio/wav")))
        await call_service.warm_greetings()
        self.assertEqual(synth.await_count, 2)
        custom = await call_service.prepare_outbound_greeting(RECORD)
        synth.assert_awaited_with(call_service.greeting_text(RECORD, False), RECORD["voice"])
        self.assertEqual(len(custom), 1120)  # 40 ms lead plus 100 ms of speech
        self.assertEqual(await call_service.prepare_outbound_greeting(
            {"voice": "", "customer_name": "", "purpose": ""}
        ), call_service._default_audio[False])
        self.assertEqual(synth.await_count, 3)
        call_service._outbound_audio[ID] = custom
        fallback = self.enterContext(patch.object(call_stream, "synthesize_speech"))

        async def pending_history(*args):
            await asyncio.Event().wait()

        self.enterContext(patch.object(call_service, "start_conversation", side_effect=pending_history))
        for inbound in (True, False):
            record = dict(RECORD)
            if inbound:
                record.update(id=call_service.inbound_id("plivo", SID), voice="", customer_name="")
            session = call_stream.CallStream(AsyncMock(), carrier, record)
            session.stream = "s1"
            sent = asyncio.Event()
            session.socket.send_json.side_effect = lambda msg: sent.set()
            task = asyncio.create_task(session.converse())
            try:
                await asyncio.wait_for(sent.wait(), 1)
                frame = session.socket.send_json.await_args_list[0].args[0]
                self.assertEqual(frame["event"], "playAudio")
                self.assertEqual(base64.b64decode(frame["media"]["payload"]), custom[:800])
                await session.interrupt()
                session.socket.send_json.assert_awaited_with({"event": "clearAudio", "streamId": "s1"})
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        fallback.assert_not_awaited()
        self.assertNotIn(ID, call_service._outbound_audio)

    async def test_warmup_failure_retries_and_shares_work(self):
        with patch.object(call_service, "_render_greeting", side_effect=[TimeoutError(), b"out", b"in"]) as render:
            await call_service.warm_greetings()
            self.assertNotIn(True, call_service._default_audio)
            results = await asyncio.gather(call_service.default_greeting(True), call_service.default_greeting(True))
            self.assertEqual(results, [b"in", b"in"])
            self.assertEqual(render.await_count, 3)

    async def test_silent_greeting_does_not_dial(self):
        wav = call_audio._pcm16_8k_to_wav_bytes(np.zeros(1600, dtype=np.int16))
        with patch.object(call_service, "synthesize_speech", return_value=(wav, "audio/wav")), \
                patch.object(telephony.Plivo, "dial") as dial:
            with self.assertRaisesRegex(ValueError, "No call was placed"):
                await call_service.create_outbound_call(to_number="+12025550124", customer_name="Test")
            dial.assert_not_awaited()

    def test_default_and_invalid_settings(self):
        provider, public = telephony.configuration()
        self.assertIsInstance(provider, telephony.Plivo)
        self.assertNotIn("offline-test", str(public))
        self.assertNotIn("testaccount", repr(provider))
        for key, value in (("PLIVO_AUTH_TOKEN", ""), ("PUBLIC_BASE_URL", "http://bad"),
                           ("TELEPHONY_PROVIDER", "typo")):
            with patch.dict(os.environ, {key: value}):
                adapter, public = telephony.configuration()
                self.assertIsNone(adapter)
                self.assertIn(key, public["missing"])

    async def test_dial(self):
        provider, _ = telephony.configuration()
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(
                201, json={"request_uuid": "request-1"})) as post:
            self.assertEqual(await provider.dial(ID, "+12025550124"), "request-1")
        self.assertEqual(post.call_args.args[0], "https://api.plivo.com/v1/Account/testaccount/Call/")
        body = post.call_args.kwargs["json"]
        self.assertEqual(body["from"], ENV["PLIVO_PHONE_NUMBER"])
        self.assertEqual(body["to"], "+12025550124")
        self.assertEqual(body["answer_url"], f"{BASE}/api/calls/plivo/answer?call_id={ID}")
        self.assertEqual(body["ring_url"], body["hangup_url"])
        self.assertEqual(body["hangup_url"], f"{BASE}/api/calls/plivo/status?call_id={ID}")

    async def test_safe_error_and_no_redial(self):
        provider, _ = telephony.configuration()
        for response in (httpx.Response(403, text="secret"), httpx.Response(201, json={})):
            with patch.object(httpx.AsyncClient, "post", return_value=response) as post:
                with self.assertRaises(RuntimeError) as error:
                    await provider.dial(ID, "+12025550124")
                post.assert_awaited_once()
                self.assertNotIn("secret", str(error.exception))
        with self.assertRaises(ValueError):
            await call_service.create_outbound_call(to_number="+12345678<+12345679")

    async def test_twilio_opt_in(self):
        os.environ.update(TELEPHONY_PROVIDER="twilio", TWILIO_ACCOUNT_SID="ACtest",
                          TWILIO_AUTH_TOKEN="test", TWILIO_FROM_NUMBER="+12025550123")
        carrier, _ = telephony.configuration()
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(
                201, json={"sid": "CA123"})) as post:
            self.assertEqual(await carrier.dial(ID, "+12025550124"), "CA123")
        self.assertIn("/twiml?", post.call_args.kwargs["data"]["Url"])
        self.assertEqual(carrier.play("s", "data")["event"], "media")
        self.assertEqual(carrier.clear("s")["event"], "clear")
        self.assertIsNotNone(ET.fromstring(carrier.stream_xml(ID)).find("Connect/Stream"))

    async def test_active_synthesis_cancelled_on_hangup(self):
        socket = AsyncMock()
        speaking = asyncio.Event()
        stopped = asyncio.Event()

        async def blocked_tts(*args):
            speaking.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def reader():
            if socket.receive_text.await_count == 1:
                return json.dumps(START)
            await asyncio.Event().wait()

        socket.receive_text.side_effect = reader
        with patch.object(call_service, "start_conversation", return_value="Hello"), \
                patch.object(call_service, "update_phone_call_status") as update, \
                patch.object(call_stream, "synthesize_speech", side_effect=blocked_tts):
            carrier, _ = telephony.configuration()
            task = asyncio.create_task(call_stream.handle_stream(socket, carrier, RECORD))
            await asyncio.wait_for(speaking.wait(), 2)
            call_stream.end_stream(ID)
            await asyncio.wait_for(task, 2)
            self.assertTrue(stopped.is_set())
            update.assert_awaited_once_with(call_id=ID, status="completed")
            self.assertNotIn(ID, call_stream._active)

    async def test_phone_prompt_and_rag_routing(self):
        seen = {}

        async def fake_tokens(**kwargs):
            seen.update(kwargs)
            yield "Mock response"

        self.addCleanup(call_service._CALL_HISTORIES.pop, ID, None)
        self.enterContext(patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "")))
        self.enterContext(patch.object(call_service, "update_phone_call_status"))
        for method in ("get_conversation", "save_user_turn", "save_assistant_turn"):
            self.enterContext(patch.object(call_service.chat_store, method, return_value=None))
        self.enterContext(patch("agents.base.stream_chat_tokens", fake_tokens))
        lookup = self.enterContext(patch("graph.workflow.lookup_knowledge_base", return_value=["our services"]))
        await call_service.start_conversation(ID, RECORD, False)
        response = await call_service.conversation_turn(ID, RECORD, "What are your prices?")
        self.assertEqual(response, "Mock response")
        lookup.assert_awaited_once()
        self.assertIn("Knowledge Specialist", seen["system_prompt"])
        self.assertIn("CRITICAL RULES FOR PHONE CALLS", seen["system_prompt"])
        self.assertIn("our services", seen["system_prompt"])
        self.assertIn("வணக்கம்", seen["history"][0]["content"])

    def test_audio_roundtrip(self):
        codes = bytes(range(256))
        pcm = call_audio._ulaw_to_pcm16(codes)
        self.assertEqual(list(pcm[[0, 127, 128, 255]]), [-32124, 0, 32124, 0])
        wav = call_audio._pcm16_8k_to_wav_bytes(pcm)
        self.assertEqual(call_audio._audio_bytes_to_ulaw_8k(wav), codes.replace(b"\x7f", b"\xff"))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams((2, 2, 24000, 0, "NONE", ""))
            out.writeframes(np.zeros(4800, dtype="<i2").tobytes())
        self.assertEqual(call_audio._audio_bytes_to_ulaw_8k(buf.getvalue()), b"\xff" * 800)

    def test_packet_boundaries_and_noise(self):
        vad = call_stream.SpeechBuffer()
        self.assertEqual(list(vad.feed(SPEECH * 2 + QUIET * 30)), [])
        self.assertEqual(list(vad.feed(SPEECH[:33])), [])
        events = list(vad.feed(SPEECH[33:] + SPEECH * 14 + QUIET * 29))
        self.assertEqual(events, [("speech", None)])
        kind, pcm = next(vad.feed(QUIET))
        self.assertEqual((kind, len(pcm)), ("turn", 7200))

    def test_mp3_playback(self):
        audio = io.BytesIO()
        with av.open(audio, "w", format="mp3") as container:
            stream = container.add_stream("mp3", rate=24000)
            stream.codec_context.layout = "mono"
            tone = (8000 * np.sin(np.arange(4800) * 0.1)).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(tone[None, :], format="s16", layout="mono")
            frame.sample_rate = 24000
            for packet in stream.encode(frame) + stream.encode(None):
                container.mux(packet)
        data = call_audio._audio_bytes_to_ulaw_8k(audio.getvalue())
        # MP3 decoders differ in whether they retain encoder priming samples.
        # Check the audible duration and bound any extra padding to one frame.
        active = np.flatnonzero(np.abs(call_audio._ulaw_to_pcm16(data)) > 350)
        self.assertAlmostEqual(active[-1] - active[0] + 1, 1600, delta=32)
        self.assertLessEqual(len(data), 1600 + 192)
        self.assertGreater(len(set(data)), 10)


class WebhookTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ENV, clear=True))
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        self.update = self.enterContext(patch.object(call_service, "update_phone_call_status"))
        self.fetch = self.enterContext(patch.object(call_service, "get_phone_call", return_value=RECORD))

    def test_inbound_xml_and_signature(self):
        path = "/api/calls/plivo/answer"
        form = {"From": "+12025550124", "CallUUID": SID, "Direction": "inbound"}
        headers = signature(path, form)
        with patch.object(call_service, "register_inbound", return_value=ID) as register:
            self.assertEqual(self.client.post(path, data=form).status_code, 403)
            tampered = {**form, "CallUUID": "wrong"}
            self.assertEqual(self.client.post(path, data=tampered, headers=headers).status_code, 403)
            register.assert_not_awaited()
            result = self.client.post(path, data=form, headers=headers)
            register.assert_awaited_once_with("plivo", SID, form["From"])
        self.assertEqual(result.status_code, 200)
        stream = ET.fromstring(result.content).find("Stream")
        self.assertEqual(stream.text, f"wss://voice.example.org/ws/call/{ID}")
        self.assertEqual(stream.get("contentType"), "audio/x-mulaw;rate=8000")
        self.assertEqual(stream.get("bidirectional"), "true")
        self.assertEqual(stream.get("keepCallAlive"), "true")
        self.assertEqual(stream.get("statusCallbackUrl"), f"{BASE}/api/calls/plivo/status?call_id={ID}")

    def test_outbound_answer_and_status(self):
        for route, event, expected in [
            ("status", "Ring", "ringing"), ("answer", "StartApp", "in-progress"),
            ("status", "started", "in-progress"), ("status", "failed", "failed"),
            ("status", "stopped", "completed"), ("status", "Hangup", "completed"),
        ]:
            path = f"/api/calls/plivo/{route}?call_id={ID}"
            params = {"CallUUID": SID, "Event": event, "RequestUUID": "request-1"}
            result = self.client.post(path, data=params, headers=signature(path, params))
            self.assertEqual(result.status_code, 200)
            self.update.assert_awaited_with(call_id=ID, call_sid=SID, status=expected)
        self.assertEqual(self.client.post(path + "&bad=1", data=params,
                                         headers=signature(path, params)).status_code, 403)

    def test_inbound_hangup(self):
        path = "/api/calls/plivo/status"
        params = {"CallUUID": SID, "Event": "Hangup", "HangupCause": "USER_BUSY"}
        self.client.post(path, json=params, headers=signature(path, params))
        self.update.assert_awaited_once_with(
            call_id=call_service.inbound_id("plivo", SID), call_sid=SID, status="busy"
        )

    def test_invalid_upgrade(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(f"/ws/call/{ID}"):
                self.fail()
        self.fetch.assert_not_awaited()

    def test_twilio_signed_gather_callback(self):
        os.environ.update(TELEPHONY_PROVIDER="twilio", TWILIO_ACCOUNT_SID="ACtest",
                          TWILIO_AUTH_TOKEN="test", TWILIO_FROM_NUMBER="+12025550123")
        path = f"/api/calls/twiml?call_id={ID}"
        digest = hmac.digest(b"test", (BASE + path + "CallSid" + SID).encode(), "sha1")
        headers = {"X-Twilio-Signature": base64.b64encode(digest).decode()}
        with patch.object(call_service, "start_conversation", return_value="Hello"), \
                patch.object(call_service, "synthesize_speech", return_value=(b"example", "audio/mpeg")):
            result = self.client.post(path, data={"CallSid": SID}, headers=headers)
        self.assertIsNotNone(ET.fromstring(result.content).find("Gather/Play"))
        self.assertEqual(self.client.post(path, data={"CallSid": SID}).status_code, 403)

    def test_stream_barge_in_and_memory(self):
        wav = call_audio._pcm16_8k_to_wav_bytes(np.ones(800, dtype=np.int16))
        synth = self.enterContext(patch.object(call_stream, "synthesize_speech", return_value=(wav, "audio/wav")))
        stt = self.enterContext(patch.object(call_stream, "transcribe_audio", return_value=("வணக்கம்", "test")))
        self.enterContext(patch.object(call_service, "_resolve_call_llm", return_value=("groq", "mock", "test")))
        for method in ("get_conversation", "save_user_turn", "save_assistant_turn"):
            self.enterContext(patch.object(call_service.chat_store, method, return_value=None))
        graph = self.enterContext(patch.object(call_service.telecaller_graph, "ainvoke",
                                              return_value={"reply": "Hello", "sources": ["source"]}))
        path = f"/ws/call/{ID}"
        with self.client.websocket_connect(path, headers=signature(path)) as ws:
            ws.send_json(START)
            audio = ws.receive_json()
            self.assertEqual(audio["event"], "playAudio")
            self.assertEqual(audio["media"]["sampleRate"], 8000)
            self.assertEqual(audio["media"]["contentType"], "audio/x-mulaw")
            self.assertEqual(len(base64.b64decode(audio["media"]["payload"])), 800)
            mark = ws.receive_json()
            self.assertEqual(mark["event"], "checkpoint")
            ws.send_json(media(SPEECH * 15))
            self.assertEqual(ws.receive_json(), {"event": "clearAudio", "streamId": "s1"})
            ws.send_json({"event": "clearedAudio", "streamId": "s1"})
            ws.send_json(media(QUIET * 30))
            self.assertEqual(ws.receive_json()["event"], "playAudio")
            reply = ws.receive_json()
            self.assertNotEqual(mark["name"], reply["name"])
            ws.send_json({**reply, "event": "playedStream"})
            ws.send_json({"event": "stop", "streamId": "s1"})
            self.assertEqual(ws.receive()["type"], "websocket.close")
        self.assertNotIn(ID, call_stream._active)
        self.assertNotIn(ID, call_service._CALL_HISTORIES)
        synth.assert_awaited_with("Hello", RECORD["voice"])
        graph.assert_awaited_once()
        self.assertEqual(graph.call_args.args[0]["user_message"], "வணக்கம்")
        self.assertEqual(graph.call_args.args[0]["conversation_id"], ID)
        self.assertEqual(graph.call_args.args[0]["requested_agent"], "auto")
        with wave.open(io.BytesIO(stt.call_args.args[0])) as wav_file:
            self.assertEqual((wav_file.getframerate(), wav_file.getnchannels()), (8000, 1))

    def test_bad_start_is_closed(self):
        path = f"/ws/call/{ID}"
        with self.client.websocket_connect(path, headers=signature(path)) as ws:
            ws.send_json({"event": "start", "start": {**START["start"], "callId": "wrong"}})
            self.assertEqual(ws.receive()["code"], 1011)
        self.update.assert_awaited_once_with(call_id=ID, status="failed")

"""Provider wire formats. The application's provider/model fields still select the LLM."""
import base64
import hashlib
import hmac
import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import httpx
from plivo.utils import validate_v3_signature
from starlette.datastructures import Headers


class UnconfirmedDial(RuntimeError):
    """The request may have reached the carrier even though no ID was returned."""


@dataclass(frozen=True)
class PhoneProvider:
    account: str = field(repr=False)
    token: str = field(repr=False)
    number: str
    base: str

    @property
    def ws_base(self) -> str:
        return self.base.replace("https://", "wss://", 1)

    async def _post(self, url: str, **kwargs) -> dict:
        # A timeout can mean the carrier already accepted the call. Never retry a dial.
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.post(url, auth=(self.account, self.token), **kwargs)
            if response.is_server_error:
                raise UnconfirmedDial(f"Voice API returned HTTP {response.status_code}")
            if not response.is_success:
                raise RuntimeError(f"Voice API returned HTTP {response.status_code}")
            result = response.json()
            if isinstance(result, dict):
                return result
        except (httpx.HTTPError, ValueError):
            pass
        raise UnconfirmedDial("Voice API response unavailable")


class Plivo(PhoneProvider):
    name = "plivo"
    keys = ("PLIVO_AUTH_ID", "PLIVO_AUTH_TOKEN", "PLIVO_PHONE_NUMBER")
    call_key = "CallUUID"
    stream_key = "streamId"

    async def dial(self, call_id: str, to: str) -> str:
        status = f"{self.base}/api/calls/plivo/status?call_id={call_id}"
        result = await self._post(
            f"https://api.plivo.com/v1/Account/{self.account}/Call/",
            json={
                "from": self.number,
                "to": to,
                "answer_url": f"{self.base}/api/calls/plivo/answer?call_id={call_id}",
                "answer_method": "POST",
                "ring_url": status,
                "ring_method": "POST",
                "hangup_url": status,
                "hangup_method": "POST",
            },
        )
        request_id = result.get("request_uuid")
        if not isinstance(request_id, str) or not request_id:
            raise UnconfirmedDial("Missing Plivo request UUID")
        return request_id

    def stream_xml(self, call_id: str) -> str:
        root = ET.Element("Response")
        stream = ET.SubElement(
            root, "Stream", bidirectional="true", keepCallAlive="true", audioTrack="inbound",
            contentType="audio/x-mulaw;rate=8000", statusCallbackMethod="POST",
            statusCallbackUrl=f"{self.base}/api/calls/plivo/status?call_id={call_id}",
        )
        stream.text = f"{self.ws_base}/ws/call/{call_id}"
        return ET.tostring(root, encoding="unicode", xml_declaration=True)

    def verify(self, headers: Headers, path: str, params: dict | None = None) -> bool:
        nonce = headers.get("x-plivo-signature-v3-nonce", "")
        signature = headers.get("x-plivo-signature-v3", "")
        if not nonce or not signature:
            return False
        if params is not None:
            return validate_v3_signature("POST", self.base + path, nonce, self.token, signature, params)
        # The WebSocket upgrade can be signed as WSS or as the HTTPS GET.
        for url in (self.ws_base + path, self.base + path):
            if validate_v3_signature("GET", url, nonce, self.token, signature):
                return True
        # Manual upgrade signature documented in the audio streaming reference.
        message = f"GET{self.base}{path}{nonce}".encode()
        expected = base64.b64encode(hmac.digest(self.token.encode(), message, "sha256"))
        return any(hmac.compare_digest(expected, value.encode()) for value in signature.split(","))

    @staticmethod
    def status(params: dict) -> str:
        event = params.get("Event", "").lower()
        cause = params.get("HangupCauseName") or params.get("HangupCause", "")
        if event == "hangup":
            outcome = {
                "USER_BUSY": "busy", "NO_ANSWER": "no-answer", "CALL_REJECTED": "rejected",
                "ORIGINATOR_CANCEL": "cancelled", "UNALLOCATED_NUMBER": "failed",
            }.get(cause.upper())
            if outcome:
                return outcome
        return {
            "started": "in-progress", "stopped": "completed", "failed": "failed",
            "ring": "ringing", "startapp": "in-progress",
        }.get(event, params.get("CallStatus", "completed" if event == "hangup" else "").lower())

    @staticmethod
    def play(stream: str, payload: str) -> dict:
        return {"event": "playAudio", "media": {
            "contentType": "audio/x-mulaw", "sampleRate": 8000, "payload": payload,
        }}

    @staticmethod
    def checkpoint(stream: str, name: str) -> dict:
        return {"event": "checkpoint", "streamId": stream, "name": name}

    @staticmethod
    def clear(stream: str) -> dict:
        return {"event": "clearAudio", "streamId": stream}

    @staticmethod
    def start_call(start: dict) -> str:
        return start.get("callId", "")

    @staticmethod
    def played(msg: dict) -> str | None:
        return msg.get("name") if msg["event"] == "playedStream" else None

    async def hangup(self, call_sid: str) -> bool:
        """Disconnect an active Plivo call cleanly via REST API."""
        if not call_sid:
            return False
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.delete(
                    f"https://api.plivo.com/v1/Account/{self.account}/Call/{call_sid}/",
                    auth=(self.account, self.token),
                )
            return response.is_success or response.status_code == 404
        except httpx.HTTPError:
            return False


def configuration() -> tuple[Plivo | None, dict]:
    name = os.getenv("TELEPHONY_PROVIDER", "plivo").strip().lower()
    cls = Plivo if name == "plivo" else None
    base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    missing = []
    number = ""
    if cls:
        account, token, number = values = [os.getenv(key, "").strip() for key in cls.keys]
        missing = [key for key, value in zip(cls.keys, values) if not value]
        if number and not re.fullmatch(r"\+?[1-9][0-9]{7,14}", number):
            missing.append(cls.keys[2])
    else:
        missing.append("TELEPHONY_PROVIDER")
    try:
        url = urlsplit(base)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.query or url.fragment or url.path or any(ch.isspace() for ch in base)):
            raise ValueError
        if url.port == 0 or not base.startswith("https://"):
            raise ValueError
    except ValueError:
        base = ""
        missing.append("PUBLIC_BASE_URL")
    adapter = cls(account, token, number, base) if cls and not missing else None
    return adapter, {
        "provider": name if cls else "unknown", "configured": adapter is not None,
        "missing": missing, "from_number": number, "public_base_url": base,
    }

import os
import unittest
from datetime import date
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import server
from services import plivo_usage


class PlivoUsageTests(unittest.TestCase):
    url = "/api/plivo/usage?start=2025-01-01&end=2025-01-02"

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PLIVO_AUTH_ID": "test-account", "PLIVO_AUTH_TOKEN": "test-key"}))
        self.api = TestClient(server.app)
        self.pages = []
        self.extras = True
        self.requests = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle),
                                   base_url="https://api.plivo.com/v1/Account/test-account/")
        self.enterContext(patch.object(plivo_usage.httpx, "AsyncClient", return_value=client))

    def handle(self, request):
        self.requests.append(request)
        if request.url.path.endswith("/UsageSummary/"):
            return self.pages.pop(0)
        if not self.extras:
            return httpx.Response(403)
        if request.url.path.endswith("/TTS/Usage/"):
            return httpx.Response(200, json={"auth_id": "test-account", "routes": {
                "http": {"requests": 3, "characters": 300, "audio_seconds": 6.4},
                "live": {"requests": 1, "characters": 190, "audio_seconds": 2.2},
            }})
        return httpx.Response(200, json={"cash_credits": "4.50", "name": "private"})

    def test_two_pages_and_separate_snapshot(self):
        self.pages = [
            httpx.Response(200, json={
                "meta": {"currency": "INR", "total_spend": 237.76, "next_page_token": "next"},
                "other_charges": [{"description": "Number Charges", "from_date": "2025-01-01",
                                   "total_amount": 236, "total_units": 1}],
                "usage": [{"product": "voice", "from_date": "2025-01-01", "direction": "inbound",
                           "duration_seconds": 120, "total_units": 2, "total_amount": 0.76}],
            }),
            httpx.Response(200, json={"meta": {}, "usage": [
                {"product": "transcription", "from_date": "2025-01-02", "total_amount": 1,
                 "duration_seconds": 90, "total_units": 1}]}),
        ]
        response = self.api.get(self.url)
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual(report["total"], 237.76)
        self.assertEqual(report["calls"], 2)
        self.assertEqual(report["voice_per_minute"], 0.38)
        self.assertEqual(report["credits_usd"], 4.5)
        self.assertEqual(report["koyal"], {"requests": 4, "characters": 490, "audio_seconds": 8.6, "estimated_inr": 0.3185})
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual(report["rows"][0]["date"], "2025-01-02")
        self.assertNotIn("test-account", response.text)
        self.assertNotIn("private", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        pages = [r for r in self.requests if "UsageSummary" in r.url.path]
        self.assertEqual(pages[1].url.params["page_token"], "next")
        self.assertEqual(pages[1].url.params["to_date"], "2025-01-03")
        self.assertTrue(all(r.method == "GET" for r in self.requests))

    def test_missing_snapshots_and_no_calls(self):
        self.extras = False
        self.pages = [httpx.Response(200, json={"meta": {"currency": "INR", "total_spend": 0}, "usage": []})]
        data = self.api.get(self.url).json()
        self.assertIsNone(data["voice_per_minute"])
        self.assertIsNone(data["credits_usd"])
        self.assertIsNone(data["koyal"])
        self.assertEqual(data["rows"], [])

    def test_summary_failure_never_shows_partial_total(self):
        self.pages = [httpx.Response(200, json={"meta": {"currency": "INR", "total_spend": 1, "next_page_token": "x"}}),
                      httpx.Response(429, text="sensitive")]
        response = self.api.get(self.url)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("sensitive", response.text)
        self.assertNotIn("total", response.json())

    def test_reject_bad_dates_and_cross_site(self):
        for end in ("2024-12-31", "2025-04-03", date.max.isoformat()):
            self.assertEqual(self.api.get(self.url.replace("2025-01-02", end)).status_code, 400)
        self.assertEqual(self.api.get(self.url, headers={"sec-fetch-site": "cross-site"}).status_code, 403)
        self.assertFalse(self.requests)

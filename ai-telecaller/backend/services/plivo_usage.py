"""Read-only Plivo billing summary. Never return account IDs or individual callers."""
import asyncio
import os
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import httpx


class UsageError(RuntimeError):
    pass


def number(value) -> Decimal:
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError("Invalid Plivo amount")
    return amount


async def _get(client, path, params=None):
    response = await client.get(path, params=params)
    if response.status_code == 429:
        raise UsageError("Plivo's usage request limit was reached. Try again in a minute.")
    if response.status_code in (401, 403):
        raise UsageError("Plivo denied access. Check the backend account permissions.")
    response.raise_for_status()
    return response.json(parse_float=Decimal)


async def _summary(client, start: date, end: date):
    params = {
        "from_date": start.isoformat(), "to_date": (end + timedelta(days=1)).isoformat(),
        "granularity": "day", "page_size": 1000,
    }
    rows = []
    calls = 0
    seconds = voice = Decimal(0)
    cursors = set()
    while True:
        page = await _get(client, "UsageSummary/", params)
        meta = page["meta"]
        if not cursors:
            currency = meta["currency"]
            if not re.fullmatch("[A-Z]{3}", currency):
                raise ValueError("Invalid currency")
            # Plivo includes the window total and non-traffic charges on page one only.
            total = number(meta["total_spend"])
            for item in page.get("other_charges") or []:
                rows.append(_row(item, "other", item["description"]))
        for item in page.get("usage") or []:
            product = item["product"]
            label = {"voice": "Voice", "zentrunk": "SIP trunking", "transcription": "Transcription",
                     "message": "Messaging"}.get(product, product)
            row = _row(item, product, label)
            rows.append(row)
            if product in ("voice", "zentrunk"):
                calls += row["units"]
                seconds += row["seconds"] or 0
                voice += row["amount"]
        cursor = meta.get("next_page_token")
        if not cursor:
            break
        if cursor in cursors or len(cursors) >= 19:
            raise UsageError("Too many Plivo results. Choose a shorter date range.")
        cursors.add(cursor)
        params["page_token"] = cursor

    return {
        "start": start, "end": end, "currency": currency, "total": total,
        "calls": calls, "voice_seconds": seconds, "voice_amount": voice,
        "voice_per_minute": round(voice * 60 / seconds, 5) if seconds else None,
        "rows": sorted(rows, key=lambda row: row["date"], reverse=True),
    }


def _row(item, product, label):
    return {
        "date": date.fromisoformat(item["from_date"][:10]),
        "product": product, "label": label, "type": item.get("type") or "",
        "direction": item.get("direction") or "", "country": item.get("country") or "",
        "units": int(item.get("total_units") or 0),
        "seconds": number(item["duration_seconds"]) if item.get("duration_seconds") is not None else None,
        "amount": number(item["total_amount"]),
    }


async def _koyal(client):
    # This endpoint has no time window. It must not be added to total_spend.
    routes = (await _get(client, "TTS/Usage/"))["routes"]
    return {field: sum(number(r[field]) for r in routes.values())
            for field in ("requests", "characters", "audio_seconds")}


async def _credits(client):
    # Account API returns cash credits in USD even for INR usage reports.
    return number((await _get(client, ""))["cash_credits"])


async def report(start: date, end: date):
    account = os.getenv("PLIVO_AUTH_ID", "").strip()
    token = os.getenv("PLIVO_AUTH_TOKEN", "").strip()
    if not account or not token:
        raise UsageError("Configure the backend Plivo credentials to view usage.")
    async with httpx.AsyncClient(
        base_url=f"https://api.plivo.com/v1/Account/{account}/", auth=(account, token), timeout=10,
    ) as client:
        summary, speech, credits = await asyncio.gather(
            _summary(client, start, end), _koyal(client), _credits(client), return_exceptions=True,
        )
    if isinstance(summary, UsageError):
        raise summary
    if isinstance(summary, Exception):
        raise UsageError("Plivo could not provide a complete usage summary. Please retry.")
    if isinstance(speech, Exception):
        speech = None
    if speech is not None and summary["currency"] == "INR":
        speech["estimated_inr"] = speech["characters"] * Decimal("0.65") / 1000
    return {**summary, "koyal": speech, "credits_usd": None if isinstance(credits, Exception) else credits,
            "retrieved_at": datetime.now(timezone.utc)}


async def fetch_call_cdr(call_uuid: str) -> dict | None:
    """Fetch exact duration and billed amount for one call from Plivo's free CDR API."""
    account = os.getenv("PLIVO_AUTH_ID", "").strip()
    token = os.getenv("PLIVO_AUTH_TOKEN", "").strip()
    if not account or not token or not call_uuid:
        return None
    try:
        async with httpx.AsyncClient(
            base_url=f"https://api.plivo.com/v1/Account/{account}/", auth=(account, token), timeout=8
        ) as client:
            resp = await client.get(f"Call/{call_uuid}/")
            if resp.status_code != 200:
                return None
            data = resp.json()
        dur = int(float(data.get("bill_duration") or data.get("call_duration") or 0))
        usd = float(data.get("total_amount") or 0.0)
        rate = 1.0 if os.getenv("PLIVO_CDR_IN_INR", "").strip().lower() == "true" else float(os.getenv("PLIVO_USD_TO_INR", "85.0"))
        return {
            "duration_seconds": max(0, dur),
            "plivo_billed_usd": round(max(0.0, usd), 6),
            "plivo_billed_inr": round(max(0.0, usd) * rate, 4),
        }
    except Exception:
        return None

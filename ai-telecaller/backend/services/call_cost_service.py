"""Per-call cost calculation for Plivo voice/Koyal, LLM tokens, and Sarvam STT."""
import math
import os
from typing import Any


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token for mixed English/Indic text)."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _default_token_per_1k(provider: str, model: str) -> float:
    """Return blended INR per 1k tokens (~90% input / 10% output) when LLM_INR_PER_1K_TOKENS is unset."""
    p = (provider or "").strip().lower()
    m = (model or "").strip().lower()
    if m.endswith(":free") or p == "ollama":
        return 0.0
    if p == "sarvam":
        return 0.0115
    if p == "groq":
        return 0.008 if "20b" in m else 0.016
    if p in {"openai", "anthropic", "google", "nvidia", "openrouter"}:
        return 0.02
    return 0.0


def compute_call_costs(
    *,
    duration_seconds: int = 0,
    koyal_chars: int = 0,
    llm_tokens: int = 0,
    sarvam_seconds: float = 0.0,
    plivo_billed_inr: float | None = None,
    provider: str = "",
    model: str = "",
) -> dict[str, Any]:
    """Compute per-call INR costs using Plivo CDR when available, otherwise duration estimate."""
    plivo_per_min = _float_env("PLIVO_INR_PER_MIN", 0.38)
    koyal_per_1k = _float_env("KOYAL_INR_PER_1K_CHARS", 0.65)
    sarvam_per_min = _float_env("SARVAM_INR_PER_MIN", 0.50)
    env_token_rate = _float_env("LLM_INR_PER_1K_TOKENS", 0.0)
    token_per_1k = env_token_rate if env_token_rate > 0 else _default_token_per_1k(provider, model)

    if plivo_billed_inr is not None and plivo_billed_inr >= 0:
        plivo_voice_inr = float(plivo_billed_inr)
        plivo_source = "plivo_cdr"
    else:
        pulses_30s = math.ceil(duration_seconds / 30) if duration_seconds > 0 else 0
        plivo_voice_inr = pulses_30s * 0.5 * plivo_per_min
        plivo_source = "estimate"
    koyal_inr = (koyal_chars / 1000.0) * koyal_per_1k
    plivo_inr = round(plivo_voice_inr + koyal_inr, 4)

    sarvam_inr = round((max(0.0, sarvam_seconds) / 60.0) * sarvam_per_min, 4)
    token_inr = round((max(0, llm_tokens) / 1000.0) * token_per_1k, 4)
    total_inr = round(plivo_inr + sarvam_inr + token_inr, 4)

    return {
        "duration_seconds": max(0, int(duration_seconds)),
        "plivo_inr": plivo_inr,
        "plivo_source": plivo_source,
        "koyal_chars": max(0, int(koyal_chars)),
        "llm_tokens": max(0, int(llm_tokens)),
        "token_inr": token_inr,
        "sarvam_seconds": round(max(0.0, float(sarvam_seconds)), 2),
        "sarvam_inr": sarvam_inr,
        "total_inr": total_inr,
    }

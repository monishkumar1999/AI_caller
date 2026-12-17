import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import anthropic
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration metadata for an LLM provider."""

    label: str
    kind: str  # "openai_compat" | "anthropic" | "google"
    env_key: str | None
    default_model: str
    models: tuple[str, ...]
    base_url: str | None = None
    base_url_env: str | None = None
    alt_env_key: str | None = None


@dataclass(frozen=True)
class ContextPreset:
    """Memory and retrieval budget for a context mode."""

    history_limit: int
    top_k: int
    max_tokens: int


CONTEXT_PRESETS: dict[str, ContextPreset] = {
    "low": ContextPreset(history_limit=4, top_k=3, max_tokens=1536),
    "high": ContextPreset(history_limit=16, top_k=10, max_tokens=4096),
}

LLM_PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        label="OpenAI",
        kind="openai_compat",
        env_key="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"),
    ),
    "anthropic": ProviderSpec(
        label="Anthropic (Claude)",
        kind="anthropic",
        env_key="ANTHROPIC_API_KEY",
        default_model="claude-3-5-haiku-latest",
        models=("claude-3-5-haiku-latest", "claude-sonnet-4-20250514"),
    ),
    "google": ProviderSpec(
        label="Google (Gemini)",
        kind="google",
        env_key="GOOGLE_API_KEY",
        default_model="gemini-2.5-flash",
        models=("gemini-2.5-flash", "gemini-2.5-pro"),
    ),
    "groq": ProviderSpec(
        label="Groq",
        kind="openai_compat",
        env_key="GROQ_API_KEY",
        default_model="openai/gpt-oss-120b",
        models=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile"),
        base_url="https://api.groq.com/openai/v1",
    ),
    "sarvam": ProviderSpec(
        label="Sarvam AI",
        kind="openai_compat",
        env_key="SARVAM_API_KEY",
        alt_env_key="SARVAM",
        default_model="sarvam-105b",
        models=("sarvam-105b", "sarvam-105b-conversations"),
        base_url="https://api.sarvam.ai/v1",
    ),
    "openrouter": ProviderSpec(
        label="OpenRouter",
        kind="openai_compat",
        env_key="OPENROUTER_API_KEY",
        default_model="nvidia/nemotron-3.5-lightning:free",
        models=(
            "nvidia/nemotron-3.5-lightning:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "openai/gpt-4o-mini",
        ),
        base_url="https://openrouter.ai/api/v1",
    ),
    "nvidia": ProviderSpec(
        label="NVIDIA NIM",
        kind="openai_compat",
        env_key="NVIDIA_API_KEY",
        alt_env_key="NVIDA_API_KEY",
        default_model="nvidia/nemotron-3.5-lightning-30b-a3b",
        models=(
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/nemotron-3.5-bolt-e4b",
        ),
        base_url="https://integrate.api.nvidia.com/v1",
    ),
    "ollama": ProviderSpec(
        label="Ollama (Local)",
        kind="openai_compat",
        env_key=None,
        default_model="llama3.2",
        models=("llama3.2", "qwen2.5:7b", "mistral"),
        base_url="http://host.docker.internal:11434/v1",
        base_url_env="OLLAMA_BASE_URL",
    ),
}


def resolve_llm_config(provider_arg: str | None = None, model_arg: str | None = None) -> tuple[str, str]:
    """Resolve the LLM provider and model from request params or env defaults."""
    env_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    provider = (provider_arg or env_provider).strip().lower()
    if provider not in LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Choose from: {', '.join(LLM_PROVIDERS)}."
        )
    spec = LLM_PROVIDERS[provider]
    env_model = os.getenv("LLM_MODEL") if provider == env_provider else None
    model = (model_arg or env_model or spec.default_model).strip() or spec.default_model
    return provider, model


def _get_provider_key(spec: ProviderSpec) -> str:
    if not spec.env_key:
        return ""
    api_key = os.getenv(spec.env_key, "").strip()
    if not api_key and spec.alt_env_key:
        api_key = os.getenv(spec.alt_env_key, "").strip()
    return api_key


def validate_provider_key(provider: str) -> str:
    """Return the API key for a provider or raise ValueError if missing."""
    spec = LLM_PROVIDERS[provider]
    if not spec.env_key:
        return ""
    api_key = _get_provider_key(spec)
    if not api_key:
        raise ValueError(f"{spec.env_key} is not set for provider '{provider}'.")
    return api_key


def get_llm_params() -> tuple[float, int]:
    """Return (temperature, max_tokens) from env with safe bounds."""
    raw_temp = os.getenv("LLM_TEMPERATURE", "0.3").strip()
    raw_tokens = os.getenv("LLM_MAX_TOKENS", "1024").strip()
    try:
        temperature = max(0.0, min(2.0, float(raw_temp)))
        max_tokens = max(64, int(raw_tokens))
    except ValueError as exc:
        raise ValueError("LLM_TEMPERATURE must be a float and LLM_MAX_TOKENS an integer.") from exc
    return temperature, max_tokens


def get_models_summary() -> dict[str, Any]:
    """Return supported LLM providers, suggested models, and configuration status."""
    default_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if default_provider not in LLM_PROVIDERS:
        default_provider = "openai"
    default_model = os.getenv("LLM_MODEL") or LLM_PROVIDERS[default_provider].default_model

    return {
        "default_provider": default_provider,
        "default_model": default_model,
        "providers": [
            {
                "id": pid,
                "label": spec.label,
                "default_model": spec.default_model,
                "models": list(spec.models),
                "configured": True if spec.env_key is None else bool(_get_provider_key(spec)),
            }
            for pid, spec in LLM_PROVIDERS.items()
        ],
    }


_OPENAI_CLIENTS: dict[tuple[str, str], AsyncOpenAI] = {}


def _get_openai_client(api_key: str, base_url: str | None) -> AsyncOpenAI:
    key = (base_url or "", api_key or "ollama")
    client = _OPENAI_CLIENTS.get(key)
    if client is None:
        # Fail fast on 429/5xx so live calls switch to fallback immediately instead of stalling 4+ seconds on retries.
        client = AsyncOpenAI(api_key=key[1], base_url=base_url, max_retries=0)
        _OPENAI_CLIENTS[key] = client
    return client


async def stream_chat_tokens(
    provider: str,
    model: str,
    api_key: str,
    system_prompt: str,
    history: list[dict[str, str]],
    user_message: str,
    history_limit: int = 10,
    max_tokens_override: int | None = None,
) -> AsyncIterator[str]:
    """Yield text tokens incrementally from the selected LLM provider."""
    spec = LLM_PROVIDERS[provider]
    temperature, env_max_tokens = get_llm_params()
    max_tokens = max_tokens_override if max_tokens_override is not None else env_max_tokens
    clean_history = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-history_limit:]
        if m.get("role") in {"user", "assistant"} and m.get("content", "").strip()
    ]

    if spec.kind == "openai_compat":
        base_url = (
            os.getenv(spec.base_url_env, spec.base_url or "")
            if spec.base_url_env
            else spec.base_url
        )
        client = _get_openai_client(api_key, base_url)
        messages: list[Any] = [
            {"role": "system", "content": system_prompt},
            *clean_history,
            {"role": "user", "content": user_message},
        ]
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if provider == "openrouter":
            create_kwargs["extra_body"] = {"reasoning": {"effort": "none"}}

        stream = await client.chat.completions.create(**create_kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
        return

    if spec.kind == "anthropic":
        client = anthropic.AsyncAnthropic(api_key=api_key)
        messages = [*clean_history, {"role": "user", "content": user_message}]
        async with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=messages,  # type: ignore[arg-type]
        ) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text
        return

    if spec.kind == "google":
        client = genai.Client(api_key=api_key, vertexai=api_key.startswith("AQ."))
        contents = [
            *[
                genai_types.Content(
                    role="model" if m["role"] == "assistant" else "user",
                    parts=[genai_types.Part.from_text(text=m["content"])],
                )
                for m in clean_history
            ],
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=user_message)],
            ),
        ]
        stream = await client.aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
        return

    raise ValueError(f"Unsupported provider kind: {spec.kind}")

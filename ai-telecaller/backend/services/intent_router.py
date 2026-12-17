"""Fast, zero-LLM-call intent classification and runtime config formatting."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentType = Literal[
    "greeting",
    "agent_identity",
    "company_introduction",
    "purpose_of_call",
    "general_conversation",
    "acknowledgement",
    "service_enquiry",
    "pricing_enquiry",
    "customer_interest",
    "customer_rejection",
    "appointment_request",
    "callback_request",
    "human_assistance",
    "end_call",
    "do_not_call",
    "unknown_intent",
]


@dataclass(frozen=True)
class IntentDecision:
    intent: IntentType
    use_rag: bool
    target_agent: Literal["general_assistant", "rag_researcher", "support_scheduler", "mail_agent"]
    should_hangup: bool = False
    do_not_call: bool = False


_DO_NOT_CALL_PATTERNS = (
    r"\b(?:do not|don't|dont|stop|never)\s+call(?:\s+me)?(?:\s+again)?\b",
    r"\bremove\s+(?:my\s+)?number\b",
    r"\b(?:dnc|do not disturb)\b",
    r"(?:இனி(?:மே|மேல்)?|திரும்ப|மறுபடியும்)\s*(?:எனக்கு\s*)?(?:கால்|call|போன்|phone)\s*(?:பண்ணா|செய்யா|அடிக்கா)தீங்க",
    r"(?:என்\s*)?நம்பரை?\s*(?:delete|remove|நீக்க)\s*(?:பண்ணுங்க|செய்ங்க)",
)

_END_CALL_PATTERNS = (
    r"\b(?:bye|goodbye|good bye|see you|hang up|cut the call|end the call|disconnect(?: the call)?)\b",
    r"\b(?:call me later|talk later|busy right now|not a good time|no thanks|nothing else|that'?s all)\b",
    r"(?:call|காலை?)\s*(?:cut|disconnect|கட்)\s*(?:பண்ணுங்க|பண்ணிடுங்க|பண்ணு)",
    r"(?:போன்|போனை)\s*(?:வைங்க|வைக்கிறேன்|வைக்கவும்|வச்சுடுங்க)",
    r"(?:இப்ப|இப்போ)\s*பேச\s*முடியாது",
    r"அப்புறம்\s*பேசலாம்",
    r"அழைப்பை\s*முடிக்கவும்",
    r"விடைபெறுகிறேன்",
    r"(?:சரி|நன்றி|ஓகே)\s*(?:பாய்|bye)",
    r"\bபாய்\b",
    r"^போதும்$",
    r"^வைக்கிறேன்$",
)

_IDENTITY_PATTERNS = (
    r"\bwho\s+(?:is\s+(?:this|speaking|calling)|are\s+you)\b",
    r"\bmay\s+i\s+know\s+who\s+(?:is\s+calling|this\s+is)\b",
    r"\bwhat(?:'s| is)\s+your\s+name\b",
    r"(?:யார்|யாருங்க|யாரு)\s*(?:நீங்க\s*)?(?:பேசுறது|பேசுவது|கால்\s*பண்ணது|அழைப்பது)",
    r"நீங்க\s*(?:யார்|யாருங்க|யாரு)",
    r"உங்க\s*(?:பேர்|பெயர்)\s*என்ன",
)

_PURPOSE_PATTERNS = (
    r"\b(?:why|what)\s+(?:did\s+you\s+call|are\s+you\s+calling|is\s+this\s+call\s+(?:about|for))\b",
    r"\bregarding\s+what\b",
    r"\bpurpose\s+of\s+(?:the\s+)?call\b",
    r"எதுக்கு\s*(?:கால்|call|போன்)\s*(?:பண்ணீங்க|பண்ணுனீங்க|அடிச்சீங்க)",
    r"என்ன\s*(?:விஷயம்|விசயம்|மேட்டர்|matter)",
    r"எந்த\s*விஷயமா\s*(?:கால்|call|பேசுறீங்க)",
)

_COMPANY_INTRO_PATTERNS = (
    r"\b(?:which|what)\s+(?:company|organization|hospital|clinic|hotel|centre|center)\b",
    r"\btell\s+me\s+about\s+(?:your\s+)?(?:company|organization|business)\b",
    r"எந்த\s*(?:கம்பெனி|கம்பனி|company|நிறுவனம்|ஆபீஸ்|office|ஹாஸ்பிடல்|ஹோட்டல்)",
    r"(?:உங்க\s*)?(?:கம்பெனி|கம்பனி|company|நிறுவனம்)\s*(?:பத்தி|என்ன\s*பண்ணுது|பெயர்|பேர்)",
)

_HUMAN_ASSISTANCE_PATTERNS = (
    r"\b(?:talk|speak|connect|transfer)\s+(?:me\s+)?(?:to\s+)?(?:a\s+)?(?:human|person|agent|manager|representative|team|someone)\b",
    r"(?:ஆள்|நபர்|மேனேஜர்|டீம்|team|manager)\s*(?:கிட்ட|கூட)\s*(?:பேசணும்|கொடுங்க|கனெக்ட்\s*பண்ணுங்க)",
)

_CALLBACK_PATTERNS = (
    r"\b(?:call\s*back|callback|call\s+me\s+back)\b",
    r"(?:கால்\s*பேக்|திரும்ப\s*கால்|அப்புறம்\s*கால்|மறுபடியும்\s*கால்)\s*(?:பண்ணுங்க|பண்ணட்டுமா|பண்ணலாமா)?",
)

_APPOINTMENT_PATTERNS = (
    r"\b(?:appointment|book|schedule|demo|meeting|consultation|visit|slot|reserve)\b",
    r"(?:டெமோ|அப்பாயின்ட்மென்ட்|மீட்டிங்|புக்|demo|appointment|meeting|book)\s*(?:பண்ண|வேணும்|போட|schedule)?",
)

_PRICING_PATTERNS = (
    r"\b(?:price|pricing|cost|rate|rates|charge|charges|fee|fees|package|packages|budget|quote|estimate)\b",
    r"விலை|கட்டணம்|செலவு|எவ்?வளவு|எவ்ளோ|எவ்வளோ|ரேட்|பிரைஸ்|ப்ரைஸ்|பிரைசிங்|காஸ்ட்|பட்ஜெட்|பேக்கேஜ்",
)

_SERVICE_PATTERNS = (
    r"\b(?:service|services|product|products|feature|features|offer|offering|solution|solutions|address|location|timing|hours|open|contact|email|phone|branch)\b",
    r"சர்வீஸ்|சேவை|ப்ராடக்ட்|புராடக்ட்|தயாரிப்பு|வசதி|முகவரி|அட்ரஸ்|லொகேஷன்|டைமிங்|நேரம்|திறப்ப|என்னென்ன\s*(?:பண்றீங்க|இருக்கு|சேவை)",
)

_INTEREST_PATTERNS = (
    r"\b(?:interested|tell\s+me\s+more|sounds\s+good|send\s+details|want\s+to\s+know\s+more|need\s+this)\b",
    r"நல்லா\s*இருக்கு|விவரம்\s*சொல்லுங்க|வேணும்|பண்ணலாம்|தெரிஞ்சுக்கணும்|ஆர்வம்\s*இருக்கு",
)

_REJECTION_PATTERNS = (
    r"\b(?:not\s+interested|no\s+need|don't\s+need|dont\s+need|already\s+have|not\s+looking)\b",
    r"(?:இன்ட்ரஸ்ட்|interest)\s*இல்ல|தேவையில்லை|தேவை\s*இல்லை|வேண்டாம்|இப்ப\s*வேண்டாம்",
)

_GREETING_EXACT = {
    "hi", "hello", "hey", "hii", "vanakkam", "good morning", "good afternoon", "good evening",
    "வணக்கம்", "ஹலோ", "ஹாய்", "கேக்குதா", "கேட்குதா", "ஹலோ கேக்குதா",
}

_ACK_EXACT = {
    "ok", "okay", "hmm", "mm", "umm", "uh", "yes", "yeah", "sure", "alright", "fine", "thanks", "thank you",
    "ஆ", "ஆஹ்", "ம்", "ம்ம்", "சரி", "சரிங்க", "ஓகே", "ஓகேங்க", "ஆமா", "ஆமாம்", "ஆமாங்க", "அப்படியா",
    "அதான்", "புரியுது", "நன்றி", "நன்றிங்க", "தேங்க்ஸ்",
}

_GENERAL_CHAT_PATTERNS = (
    r"\b(?:how\s+are\s+you|weather|joke|capital\s+of|what\s+is\s+python|translate)\b",
    r"எப்படி\s*இருக்கீங்க|நல்லா\s*இருக்கீங்களா",
)

_MAIL_KEYWORDS = (
    "send mail", "send email", "send an email", "send a mail",
    "email to", "mail to", "write an email", "draft email", "compose email",
)


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pat, text, re.I) for pat in patterns)


def format_runtime_config(runtime_config: dict[str, str] | None) -> str:
    """Render runtime configuration into a concise prompt block separated from RAG."""
    cfg = runtime_config or {}
    lines = []
    if cfg.get("agent_identity"):
        lines.append(f"- Agent Identity: {cfg['agent_identity']}")
    if cfg.get("company_name"):
        lines.append(f"- Company Name: {cfg['company_name']}")
    if cfg.get("company_description"):
        lines.append(f"- Company Description: {cfg['company_description']}")
    if cfg.get("call_purpose"):
        lines.append(f"- Purpose of Call: {cfg['call_purpose']}")
    if cfg.get("customer_name"):
        lines.append(f"- Customer Name: {cfg['customer_name']}")
    if cfg.get("campaign_objective"):
        lines.append(f"- Campaign Objective: {cfg['campaign_objective']}")
    if cfg.get("preferred_language"):
        lines.append(f"- Preferred Language: {cfg['preferred_language']}")
    if cfg.get("call_direction"):
        lines.append(f"- Call Direction: {cfg['call_direction']}")
    return "\n".join(lines)


def classify_intent(
    message: str,
    history: list[dict[str, str]] | None = None,
    runtime_config: dict[str, str] | None = None,
) -> IntentDecision:
    """Classify caller/user utterance into one of 16 intents without an extra LLM call."""
    raw = (message or "").strip()
    lowered = raw.lower()
    cleaned = re.sub(r"[!?.,…]+", " ", lowered).strip()
    cfg = runtime_config or {}

    if _matches_any(lowered, _DO_NOT_CALL_PATTERNS):
        return IntentDecision("do_not_call", False, "general_assistant", should_hangup=True, do_not_call=True)

    if _matches_any(lowered, _END_CALL_PATTERNS) or cleaned in {"bye", "goodbye", "பாய்", "வேண்டாம்"}:
        # "வேண்டாம்" alone can be rejection or end call; treat explicit disconnect/bye as end_call
        if cleaned == "வேண்டாம்" and not re.search(r"bye|பாய்|cut|வை", lowered):
            return IntentDecision("customer_rejection", False, "general_assistant")
        return IntentDecision("end_call", False, "general_assistant", should_hangup=True)

    if any(kw in lowered for kw in _MAIL_KEYWORDS):
        return IntentDecision("service_enquiry", True, "mail_agent")

    if _matches_any(lowered, _HUMAN_ASSISTANCE_PATTERNS):
        return IntentDecision("human_assistance", False, "support_scheduler")

    if _matches_any(lowered, _CALLBACK_PATTERNS):
        return IntentDecision("callback_request", False, "support_scheduler")

    if _matches_any(lowered, _APPOINTMENT_PATTERNS):
        return IntentDecision("appointment_request", True, "support_scheduler")

    if _matches_any(lowered, _IDENTITY_PATTERNS):
        return IntentDecision("agent_identity", False, "general_assistant")

    if _matches_any(lowered, _PURPOSE_PATTERNS):
        return IntentDecision("purpose_of_call", False, "general_assistant")

    if _matches_any(lowered, _COMPANY_INTRO_PATTERNS):
        # Answer directly from runtime config if company_description is already configured and no deeper detail requested.
        needs_rag = not bool(cfg.get("company_description")) or bool(
            re.search(r"address|location|timing|team|service|product|முகவரி|அட்ரஸ்|சேவை", lowered)
        )
        return IntentDecision("company_introduction", needs_rag, "rag_researcher" if needs_rag else "general_assistant")

    if _matches_any(lowered, _REJECTION_PATTERNS):
        return IntentDecision("customer_rejection", False, "general_assistant")

    if cleaned in _GREETING_EXACT or re.fullmatch(
        r"(?:(?:நான் பேசுறது|நான் பேசுவது|என் குரல்|ஹலோ)\s+)?(?:நல்லா\s+)?(?:கேக்குதா|கேட்குதா|கேட்கிறதா|கேட்குதுங்களா)",
        cleaned,
    ):
        return IntentDecision("greeting", False, "general_assistant")

    if cleaned in _ACK_EXACT or re.fullmatch(r"(?:ok(?:ay)?|சரி|சரிங்க|ஓகே|ஆமா|ஆமாம்|ம்+)(?:\s+(?:ok(?:ay)?|சரி|ஓகே|ஆமா|ம்+))*", cleaned):
        return IntentDecision("acknowledgement", False, "general_assistant")

    if _matches_any(lowered, _PRICING_PATTERNS):
        return IntentDecision("pricing_enquiry", True, "rag_researcher")

    if _matches_any(lowered, _SERVICE_PATTERNS):
        return IntentDecision("service_enquiry", True, "rag_researcher")

    if _matches_any(lowered, _INTEREST_PATTERNS):
        return IntentDecision("customer_interest", True, "rag_researcher")

    if _matches_any(lowered, _GENERAL_CHAT_PATTERNS):
        return IntentDecision("general_conversation", False, "general_assistant")

    # Continue an active booking flow only if the assistant just asked for booking/contact details
    # and has not already confirmed it.
    last_assistant = next(
        (m.get("content", "").lower() for m in reversed(history or []) if m.get("role") == "assistant"),
        "",
    )
    if (
        last_assistant
        and "confirm" not in last_assistant
        and any(kw in last_assistant for kw in ("preferred time", "phone number", "email", "பெயர்", "நேரம்"))
    ):
        return IntentDecision("appointment_request", True, "support_scheduler")

    # Unknown intent: only hit RAG if it looks like an actual domain/factual question.
    if "?" in raw or len(raw.split()) >= 4:
        return IntentDecision("unknown_intent", True, "rag_researcher")

    return IntentDecision("unknown_intent", False, "general_assistant")

"""Phone-only Tamil phrasing and English search hints for dynamic RAG."""
import re

MISSING_TA = "அந்த விவரம் இப்ப என்கிட்ட இல்ல. வேணும்னா எங்க டீம் கால் பண்ணட்டுமா?"


STYLE = """
Reply in ONE or TWO short natural spoken Chennai Tamil sentences. Use Tamil script with common English words in English letters. Use எங்க, நாங்க, இருக்கு, பண்றோம். No introductions, no formal literary Tamil, no repeated questions. Only include the facts requested. Never volunteer contact details or registration numbers. Don't invent anything. Use Agent Runtime Configuration for identity, company, and call purpose.
Use examples only as patterns, fill in real values from runtime config or context. Do not output brackets.
- காலையில [time] மணிக்குத் திறப்போம்.
- நாங்க [service] பண்றோம்.
- இதுக்கு [price] ரூபாய் ஆகும்.
Always answer in Tamil unless asked to switch.
"""

# IndicConformer spells English words in Tamil script. These aliases affect only
# retrieval, never the saved transcript or the question passed to the model.
_TOPICS = (
    (r"சி\s*ஆர்\s*எம்|\bcrm\b", "CRM"),
    (r"ஈ\s*ஆர்\s*பி|\berp\b", "ERP"),
    (r"எல்\s*ஆர்\s*எம்|\blrm\b", "LRM"),
    (r"எஃ?ப்\s*எஸ்\s*ஏ|\bfsa\b", "FSA"),
    (r"எஸ்\s*ஈ\s*பி|\bsep\b", "SEP"),
    (r"ஈ\s*பி\s*ஏ|\beba\b", "EBA"),
    (r"டெவ்\s*ஆப்ஸ்|டெவாப்ஸ்|டெவோப்ஸ்|dev\s*ops", "DevOps"),
    (r"லீட்|தலைவர்|லீடர்|\blead\b", "team lead"),
    (r"சி\s*ஈ\s*ஓ|நிறுவனர்|ஃபவுண்டர்|\bceo\b|founder", "CEO founder"),
    (r"டீம்|ஊழியர்|\bteam\b", "team members"),
    (r"முகவரி|அட்ரஸ்|லொகேஷன்|address|location", "address location"),
    (r"ஆ[ஃப]*பீஸ்|ஆபிஸ்|அலுவலக|office", "office"),
    (r"டைமிங்|நேரம்|திறப்ப|timings?|working hours", "working hours"),
    (r"போன் நம்பர்|தொடர்பு|கான்டாக்ட்|மெயில்|contact|email", "contact phone email"),
    (r"சர்வீஸ்|சேவை|என்னெல்லாம் பண்|என்னென்ன பண்|services?", "services"),
    (r"ப்ராடக்ட்|புராடக்ட்|தயாரிப்பு|products?", "products"),
    (r"வெப்\s*சைட்|வலைத்தள|வலைதள|website", "website web development"),
    (r"மொபைல்|மொபைல் ஆப்|mobile app", "mobile application development"),
    (r"டிஜிட்டல் மார்க்கெட்டிங்|digital marketing", "digital marketing"),
    (r"சாப்ட்வேர்|மென்பொருள்|software", "software"),
    (r"சப்போர்ட்|ஆதரவு|support", "support"),
)
_PRICE = re.compile(r"விலை|கட்டண|செலவு|எவ்?வளவு|எவ்ளோ|எவ்வளோ|ரேட்|பிரைஸ்|ப்ரைஸ்|பிரைசிங்|காஸ்ட்|pricing|price|cost|charges?", re.I)
_BOOK = re.compile(r"டெமோ|அப்பாயின்ட்மென்ட்|மீட்டிங்|கால் பேக்|demo|appointment|call\s?back|schedule|meeting|\bbook\b", re.I)


def _topics(text: str) -> list[str]:
    return [label for pattern, label in _TOPICS if re.search(pattern, text, re.I)]


def search_query(message: str, previous: str = "") -> str:
    """Expand short follow-ups with the previous subject, dropping stale topics."""
    if not re.search(r"[\u0b80-\u0bff]", message):
        return ""
    topics = _topics(message)
    price = _PRICE.search(message)
    if not topics and (price or re.search(r"அது|அதுக்கு|அதுல|அந்த|இதுக்கு|இதுல", message)):
        topics = _topics(previous)
    if "office" in topics and "எங்க" in message:
        topics.append("address location")
    if price and not topics:
        topics.append("pricing")
    if not topics:
        return ""
    terms = re.findall(r"[A-Za-z][A-Za-z0-9.-]*", message)
    return " ".join(dict.fromkeys(topics + terms))


def phone_agent(message: str, history: list[dict[str, str]]) -> str:
    """Keep booking details together until the caller changes the subject."""
    if small_talk(message):
        return "auto"
    recent = [m["content"] for m in reversed(history) if m.get("role") == "user"]
    for i, text in enumerate([message, *recent]):
        if _PRICE.search(text):
            return "rag_researcher" if i == 0 else "auto"
        if _BOOK.search(text):
            return "support_scheduler"
        if _topics(text) or "?" in text or re.search(r"என்னென்ன|யார்|யாரு|எப்படி", text):
            return "rag_researcher" if i == 0 else "auto"
    return "auto"


def small_talk(message: str) -> str | None:
    """Only short-circuit audio checks and thanks; let greetings go to the LLM with call context."""
    cleaned = re.sub(r"[.,!?…]+", "", message.casefold()).strip()
    if cleaned in {"நன்றி", "தேங்க்ஸ்", "thank you", "thanks"}:
        return "பரவாயில்லங்க!"
    if re.fullmatch(r"(?:(?:நான் பேசுறது|நான் பேசுவது|என் குரல்|ஹலோ) )?(?:நல்லா )?(?:கேக்குதா|கேட்குதா|கேட்கிறதா|கேட்கிறேன் அல்லவா|கேட்குதுங்களா)", cleaned):
        return "ஆமாங்க, நல்லா கேட்குது. சொல்லுங்க."
    return None


_SPOKEN = {
    "உங்களுடைய": "உங்க", "உங்கள்": "உங்க", "நீங்கள்": "நீங்க",
    "எங்களுடைய": "எங்க", "எங்கள்": "எங்க", "நாங்கள்": "நாங்க",
    "வேண்டும்": "வேணும்", "வேண்டுமா": "வேணுமா", "விரும்புகிறீர்கள்": "விரும்புறீங்க",
    "விரும்புகிறீர்களா": "விரும்புறீங்களா", "கேட்கிறீர்கள்": "கேக்குறீங்க",
    "சொல்லுங்கள்": "சொல்லுங்க", "தெரிவிக்கவும்": "சொல்லுங்க",
    "உள்ளது": "இருக்கு", "இருக்கிறது": "இருக்கு", "இருக்கிறோம்": "இருக்கோம்",
    "செய்கிறோம்": "பண்றோம்", "செய்யலாம்": "பண்ணலாம்", "வழங்குகிறோம்": "கொடுக்குறோம்",
    "எப்போது": "எப்போ", "எங்கே": "எங்க", "நாளை": "நாளைக்கு", "இன்று": "இன்னைக்கு",
}
_FORMAL = re.compile(r"(?<![\w\u0b80-\u0bff])(" + "|".join(_SPOKEN) + r")(?![\w\u0b80-\u0bff])")

# Ignore extra directory fields when a model copies a whole contact card.
_DETAILS = (
    (r"தொடர்பு|போன்|ஃபோன்|நம்பர்|வாட்ஸ்|மெயில்|phone|contact|number|whatsapp|email",
     r"தொடர்பு எண்|(?:போன்|ஃபோன்) நம்பர்|\b(?:whatsapp|phone|mobile|contact|e-?mail)(?:\s+(?:no\.?|number))?\s*[:：]"),
    (r"பதிவு|சிஐஎன்|சி ஐ என்|cin\b|registration", r"\bCIN\s*[:：]"),
)


def _phone_text(text: str, question: str) -> str:
    if not re.search(r"[\u0b80-\u0bff]", question):
        return text
    for requested, field in _DETAILS:
        if not re.search(requested, question, re.I):
            text = re.split(field, text, maxsplit=1, flags=re.I)[0].rstrip(" ,;:-")
    if not text:
        return MISSING_TA
    # Multilingual models sometimes splice unrelated scripts into Tamil words.
    if re.search(r"[\u0b80-\u0bff]", text) and any(
        c.isalpha() and not (c.isascii() or "\u0b80" <= c <= "\u0bff") for c in text
    ):
        return MISSING_TA
    return text


def spoken_reply(text: str, question: str = "") -> str:
    """Conservative backstop for formal words that survive the phone prompt."""
    text = _phone_text(text, question)
    if re.search(r"\[(?:name|time|service|price)\]", text, re.I):
        return "அந்த விவரம் இப்ப என்கிட்ட இல்ல."
    lead = re.fullmatch(r"DevOps lead:\s*([\w .'-]+?)[.]?", text, re.I)
    if lead:
        return f"{lead[1]} தான் எங்க DevOps lead."
    # Models sometimes echo the caller's second-person verb in a service list.
    if "services" in _topics(question):
        text = re.sub(r"^(?:எங்களுக்கு|நாங்க|நாங்கள்) ([^.!?]+) பண்றீங்க[.]?$", r"நாங்க \1 பண்றோம்.", text)
        text = re.sub(r"(?<=[a-zA-Z]) மற்றும் (?=[a-zA-Z])", ", ", text)
    text = re.sub(r"வலைத்தளங்கள்|வலைத்தளம்|வெப்சைட்", "website", text)
    text = re.sub(r"மென்பொருள்|சாப்ட்வேர்", "software", text)
    text = re.sub(r"பண்ணும்([.!?]?)$", r"பண்றோம்\1", text)
    text = re.sub(r"(?:₹|\bRs\.?|\bINR)\s*([\d,.]+)\s*ரூபாய்", r"\1 ரூபாய்", text, flags=re.I)
    return _FORMAL.sub(lambda m: _SPOKEN[m[0]], text)

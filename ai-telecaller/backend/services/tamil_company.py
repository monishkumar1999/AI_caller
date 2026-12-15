"""Short Tamil phone answers from labelled company facts in retrieved passages."""
import re


LOCATION = "office address location"
DIRECTOR = "leadership team managing director"
TEAM = "leadership team members"
OWNER = "company owner"
FOUNDER = "company founder"
CEO = "company CEO"
CLARIFY = "கம்பெனியை யார் நடத்துறாங்கன்னு கேக்குறீங்களா, இல்ல டீம்ல யாரெல்லாம் இருக்காங்கன்னு கேக்குறீங்களா?"
MISSING = "அந்த விவரம் இப்ப என்கிட்ட இல்ல. எங்க டீம் கால் பண்ணட்டுமா?"

_COMPANY = re.compile(r"கம்பெனி|கம்பனி|நிறுவன|company|organization|hospital|clinic|hotel|centre|center", re.I)
_OFFICE = re.compile(r"ஆஃ?ப[ீி]ஸ்|அலுவலக|office", re.I)
_WHERE = re.compile(r"எங்கே?\s*(?:இருக்|இருங்|உள்ள|அமை|$)|எந்த\s*(?:ஊர்|ஊரு|ஏரியா|இடம்|பகுதி)|where", re.I)
_ADDRESS = re.compile(r"முகவரி|அட்ரஸ்|அட்ரெஸ்|லொகேஷன்|address|location", re.I)
_CONTACT = re.compile(r"போன்|ஃபோன்|வாட்ஸ்அப்|மெயில்|தொடர்பு|contact|phone|whatsapp|mail", re.I)
_WHO = re.compile(r"(?:^|\s)(?:யார|யாவர்)|\bwho\b", re.I)
_TEAM = re.compile(r"டீம்|ஊழியர்|team|ஸ்டாஃப்", re.I)


def question(message: str) -> str | None:
    """Use a precise search only for a single clear company question."""
    text = " ".join(message.lower().strip(" .!?").split())
    if not re.search(r"[\u0b80-\u0bff]", text) or _CONTACT.search(text):
        return None
    if re.search(r"விலை|பிரைஸ்|டெமோ|மீட்டிங்|கட்டண|வேலை|price|demo|book|meeting|job|english|ஆங்கில", text):
        return None
    company = _COMPANY.search(text)
    if not _WHO.search(text):
        if _WHERE.search(text) and (company or _OFFICE.search(text)):
            return LOCATION
        if _ADDRESS.search(text) and (company or _OFFICE.search(text) or
                re.fullmatch(r"(?:உங்க(?:ள்)? |புல் |full )?(?:முகவரி|அட்ரெ?ஸ்|லொகேஷன்|address|location)(?: சொல்லுங்க| என்ன| வேணும்)?", text)):
            return LOCATION
    for pattern, key in (
        (r"ஓனர்|உரிமையாளர்|\bowner\b", OWNER),
        (r"நிறுவனர்|ஃ?ப(?:வு|ௌ)ண்டர்|தொடங்கி|ஆரம்பிச்ச|founder", FOUNDER),
        (r"சி\s*ஈ\s*ஓ|\bceo\b", CEO),
        (r"எம்\s*டி|மேனேஜிங் டைரக்டர்|நிர்வாக இயக்குநர்|managing director|\bmd\b", DIRECTOR),
    ):
        if re.search(pattern, text) and (_WHO.search(text) or len(text.split()) <= 2):
            return key
    if re.fullmatch(r"(?:கம்பெனி(?:யை|ய)? )?நடத்துற(?:வங்க|வரு|வர்)(?: பத்தி)?", text):
        return DIRECTOR
    if company and re.search(r"நடத்துற|நடத்தற|நடத்துகிற|நிர்வகி", text) and _WHO.search(text):
        return DIRECTOR
    if re.search(r"லீட்|lead|மேனேஜர்|manager|சப்போர்ட்|support|சேல்ஸ்|sales", text):
        return None
    if (_TEAM.search(text) and re.search(r"யாரெல்லாம்|யாரு? யாரு?|யார் யார்|மெம்பர்ஸ்", text)
            or company and re.search(r"யாரெல்லாம் இருக்க|யார் யார் இருக்க|யாரு யாரு இருக்க", text)
            or text in {"டீம்", "டீம் பத்தி", "டீம்ல இருக்கிறவங்க", "டீம் பத்தி சொல்லுங்க"}):
        return TEAM
    if company and _WHO.search(text) and re.search(r"யாரு?ட்?\s*யார|யார்\s*யார்|யாரு இந்த|யாரோட|யாருடைய", text):
        return CLARIFY
    return None


# Pronunciation hints only. A place name or number must be in the indexed address.
_PLACES = {
    "choolaimedu": "சூளைமேடு", "chennai": "சென்னை",
    "kamala nehru nagar": "கமலா நேரு நகர்",
    "1st street": "முதல் தெரு", "2nd street": "ரெண்டாவது தெரு", "3rd street": "மூணாவது தெரு",
}


def _address(lines: list[str], message: str) -> str:
    for line in lines:
        match = re.match(r"address\s*:\s*(.*)", line, re.I)
        if not match:
            continue
        address = re.split(r"\s+(?:phone|tel|email|whatsapp|mobile|contact)\b|\||;", match[1], flags=re.I)[0]
        if _CONTACT.search(address) or re.search(r"@|\d{7,}", address):
            continue
        pin = re.search(r"\b\d{6}\b", address)
        address = re.split(r"\s*[-, ]\s*\d{6}\b|,\s*Tamil Nadu\b|,\s*India\b", address, flags=re.I)[0]
        parts = [p.strip(" .") for p in address.split(",") if p.strip(" .")]
        if len(parts) < 2:
            continue
        spoken = [_PLACES.get(p.lower(), p) for p in parts]
        if len(spoken) == 5 and re.fullmatch(r"\d+[\w/-]*", spoken[0]) and spoken[-2:] == ["சூளைமேடு", "சென்னை"]:
            number, area, street, locality, city = spoken
            answer = f"எங்க ஆபீஸ் {city} {locality}ல இருக்கு. {area}, {street}, டோர் நம்பர் {number}."
        else:
            answer = "எங்க ஆபீஸ் அட்ரஸ், " + ", ".join(spoken) + "."
        if pin and re.search(r"பின்\s*கோடு?|pin\s*code|முழு|full", message, re.I):
            answer += " பின்கோடு " + " ".join(pin[0]) + "."
        return answer
    return MISSING


_ROLES = {
    DIRECTOR: ("Managing Director", "மேனேஜிங் டைரக்டர்"),
    OWNER: ("Owner", "ஓனர்"), FOUNDER: ("Founder", "ஃபவுண்டர்"), CEO: ("CEO", "சி.இ.ஓ"),
    "devops": ("Lead, DevOps", "DevOps லீட்"), "tech": ("Tech Lead", "டெக் லீட்"),
}


def answer(message: str, sources: list[str]) -> str | None:
    """Read only the requested fields. Never infer ownership from a job title."""
    key = question(message)
    if key is None:
        return None
    if key == CLARIFY:
        return CLARIFY
    lines = [line.strip(" \t•*-|\x7f") for doc in sources for line in doc.splitlines()]
    if key == LOCATION:
        return _address(lines, message)
    replies = []
    for role in ([DIRECTOR, "devops", "tech"] if key == TEAM else [key]):
        label, spoken = _ROLES[role]
        for line in lines:
            match = re.fullmatch(rf"(.+?)\s+[-–—]\s+{re.escape(label)}|{re.escape(label)}\s*:\s*(.+)", line, re.I)
            if match:
                name = match[1] or match[2]
                if re.fullmatch(r"[A-Za-z\u0b80-\u0bff .'-]{2,60}", name):
                    replies.append(f"{name} தான் எங்க {spoken}." if key != TEAM else f"{spoken} {name}")
                    break
    if not replies:
        return MISSING
    return "எங்க டீம்ல " + ", ".join(replies) + " இருக்காங்க." if key == TEAM else replies[0]

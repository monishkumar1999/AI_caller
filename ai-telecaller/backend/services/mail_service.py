import json
import os
import re
import smtplib
from email.message import EmailMessage

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def extract_email_draft(text: str) -> tuple[str, dict[str, str] | None]:
    """Extract a JSON email draft block from LLM output, returning (clean_text, draft)."""
    match = re.search(r"EMAIL_DRAFT:\s*(\{.*\})", text, re.DOTALL)
    if not match:
        return text, None

    raw_json = match.group(1).strip()
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return text, None

    draft = {
        "to": str(parsed.get("to", "")).strip(),
        "subject": str(parsed.get("subject", "")).strip(),
        "body": str(parsed.get("body", "")).strip(),
    }
    clean_text = text[: match.start()].strip()
    if not clean_text:
        clean_text = "I have prepared this email draft for your approval. Review or edit it below before sending."
    return clean_text, draft


def send_email_smtp(to_addr: str, subject: str, body: str) -> None:
    """Send an approved email via SMTP using environment configuration."""
    to_clean = to_addr.strip()
    if not _EMAIL_RE.match(to_clean):
        raise ValueError(f"Invalid recipient email address: '{to_clean}'.")
    if not subject.strip():
        raise ValueError("Email subject cannot be empty.")
    if not body.strip():
        raise ValueError("Email body cannot be empty.")

    host = os.getenv("SMTP_HOST", "").strip()
    port_raw = os.getenv("SMTP_PORT", "587").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    from_addr = os.getenv("SMTP_FROM", "").strip() or user
    use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"}

    if not host or not user or not password:
        raise RuntimeError(
            "SMTP_HOST, SMTP_USER, and SMTP_PASSWORD must be configured in .env to send emails."
        )

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"SMTP_PORT must be an integer, got '{port_raw}'.") from exc

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_clean
    msg["Subject"] = subject.strip()
    msg.set_content(body.strip())

    with smtplib.SMTP(host, port, timeout=20) as server:
        if use_tls:
            server.starttls()
        server.login(user, password)
        server.send_message(msg)

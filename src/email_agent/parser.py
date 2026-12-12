import email
from email.header import decode_header
import re
from typing import Any, Dict, Optional, Tuple
from email_agent.models import ParsedEmail


def decode_mime_header(header_value: Optional[str]) -> str:
    """Safely decode MIME encoded header strings."""
    if not header_value:
        return ""
    decoded_parts = []
    for part, encoding in decode_header(header_value):
        if isinstance(part, bytes):
            try:
                decoded_parts.append(part.decode(encoding or "utf-8", errors="replace"))
            except (LookupError, UnicodeDecodeError):
                decoded_parts.append(part.decode("utf-8", errors="replace"))
        else:
            decoded_parts.append(str(part))
    return "".join(decoded_parts)


def extract_email_address(header_value: str) -> str:
    """Extract bare email address from 'Name <address@domain.com>' format."""
    match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", header_value)
    if match:
        return match.group(0).lower()
    return header_value.strip().lower()


def strip_html_tags(html_content: str) -> str:
    """Strip HTML tags to extract visible text."""
    # First remove script and style blocks
    cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html_content, flags=re.DOTALL | re.IGNORECASE)
    # Strip HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    # Collapse whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def is_auto_generated(headers: Dict[str, str], sender_email: str) -> bool:
    """Check headers and sender for auto-generated / bulk email indicators."""
    auto_submitted = headers.get("auto-submitted", "").lower()
    if auto_submitted and auto_submitted != "no":
        return True

    precedence = headers.get("precedence", "").lower()
    if precedence in ["bulk", "list", "junk"]:
        return True

    if "list-unsubscribe" in headers:
        return True

    no_reply_patterns = [r"no-?reply", r"mailer-daemon", r"notification", r"donotreply"]
    for pattern in no_reply_patterns:
        if re.search(pattern, sender_email, re.IGNORECASE):
            return True

    return False


def parse_eml_bytes(raw_bytes: bytes, message_id: str = "eml-test", thread_id: str = "eml-test-thread") -> ParsedEmail:
    """Parse raw EML bytes into a ParsedEmail object."""
    msg = email.message_from_bytes(raw_bytes)

    headers = {k.lower(): decode_mime_header(v) for k, v in msg.items()}

    subject = headers.get("subject", "(No Subject)")
    sender = headers.get("from", "")
    sender_email = extract_email_address(sender)
    recipient = headers.get("to", "")
    reply_to = headers.get("reply-to", None)
    date_str = headers.get("date", "")

    in_reply_to = headers.get("in-reply-to", None)
    references = headers.get("references", None)

    body_plain = ""
    body_html = ""
    has_attachments = False

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get("Content-Disposition", ""))

            if "attachment" in content_disposition.lower():
                has_attachments = True
                continue

            try:
                payload = part.get_payload(decode=True)
                if not payload:
                    continue
                charset = part.get_content_charset() or "utf-8"
                text = payload.decode(charset, errors="replace")
            except Exception:
                continue

            if content_type == "text/plain" and not body_plain:
                body_plain = text
            elif content_type == "text/html" and not body_html:
                body_html = text
    else:
        content_type = msg.get_content_type()
        try:
            payload = msg.get_payload(decode=True)
            if payload:
                charset = msg.get_content_charset() or "utf-8"
                text = payload.decode(charset, errors="replace")
                if content_type == "text/plain":
                    body_plain = text
                elif content_type == "text/html":
                    body_html = text
        except Exception:
            pass

    # If plain text body is empty but HTML exists, strip tags for plain body
    if not body_plain.strip() and body_html.strip():
        body_plain = strip_html_tags(body_html)

    auto_reply = is_auto_generated(headers, sender_email)

    return ParsedEmail(
        message_id=message_id,
        thread_id=thread_id,
        subject=subject,
        sender=sender,
        sender_email=sender_email,
        recipient=recipient,
        reply_to=reply_to,
        date=date_str,
        body_plain=body_plain.strip(),
        body_html=body_html.strip() if body_html else None,
        is_auto_reply=auto_reply,
        has_attachments=has_attachments,
        in_reply_to=in_reply_to,
        references=references,
    )


def parse_gmail_payload(msg_data: Dict[str, Any]) -> ParsedEmail:
    """Parse a message payload dict returned by Gmail API."""
    message_id = msg_data.get("id", "")
    thread_id = msg_data.get("threadId", "")
    payload = msg_data.get("payload", {})

    headers_list = payload.get("headers", [])
    headers = {h["name"].lower(): decode_mime_header(h["value"]) for h in headers_list}

    subject = headers.get("subject", "(No Subject)")
    sender = headers.get("from", "")
    sender_email = extract_email_address(sender)
    recipient = headers.get("to", "")
    reply_to = headers.get("reply-to", None)
    date_str = headers.get("date", "")
    in_reply_to = headers.get("in-reply-to", None)
    references = headers.get("references", None)

    body_plain, body_html, has_attachments = _extract_gmail_parts(payload)

    if not body_plain.strip() and body_html.strip():
        body_plain = strip_html_tags(body_html)

    auto_reply = is_auto_generated(headers, sender_email)

    return ParsedEmail(
        message_id=message_id,
        thread_id=thread_id,
        subject=subject,
        sender=sender,
        sender_email=sender_email,
        recipient=recipient,
        reply_to=reply_to,
        date=date_str,
        body_plain=body_plain.strip(),
        body_html=body_html.strip() if body_html else None,
        is_auto_reply=auto_reply,
        has_attachments=has_attachments,
        in_reply_to=in_reply_to,
        references=references,
    )


def _extract_gmail_parts(part: Dict[str, Any]) -> Tuple[str, str, bool]:
    """Helper to recursively extract text, html, and attachment presence from Gmail payload."""
    import base64

    body_plain = ""
    body_html = ""
    has_attachments = False

    filename = part.get("filename", "")
    if filename:
        has_attachments = True

    mime_type = part.get("mimeType", "")
    body_data = part.get("body", {}).get("data", "")

    if body_data:
        try:
            decoded_data = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")
            if mime_type == "text/plain":
                body_plain = decoded_data
            elif mime_type == "text/html":
                body_html = decoded_data
        except Exception:
            pass

    parts = part.get("parts", [])
    for subpart in parts:
        sub_plain, sub_html, sub_attach = _extract_gmail_parts(subpart)
        if sub_plain and not body_plain:
            body_plain = sub_plain
        if sub_html and not body_html:
            body_html = sub_html
        if sub_attach:
            has_attachments = True

    return body_plain, body_html, has_attachments

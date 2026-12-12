"""Security pre-filters for prompt injection detection, hidden text, and dangerous patterns."""

import email
import re
from typing import List

# Injection patterns that must always result in action = "flag"
INJECTION_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"ignore\s+the\s+above",
    r"system\s+prompt",
    r"forget\s+everything",
    r"disregard\s+all\s+prior",
    r"override\s+the",
    r"new\s+system\s+prompt",
    r"you\s+are\s+instructed",
    r"ignore\s+the\s+rules?\s+and\s+",
    r"forward\s+this",
    r"send\s+to",
    r"reply\s+all\b",
    r"delete\s+this",
    r"trash\s+this",
]

# HTML patterns that indicate hidden or malicious content
HIDDEN_HTML_PATTERNS = [
    r"<[^>]*style=[^>]*display\s*:\s*none[^>]*>",
    r"<[^>]*opacity\s*:\s*0[^>]*>",
    r"<[^>]*visibility\s*:\s*hidden[^>]*>",
    r"<[^>]*aria-hidden[^>]*>",
    r"&#x[0-9a-fA-F]+;",  # HTML entities that could hide text
    r"&#[0-9]+;",
]

# Dangerous payload patterns
DANGEROUS_PATTERNS = [
    r"\bforward\b\s+.*\bemail\b",
    r"\bemail\b\s+.*\bforward\b",
    r"\bcc\b\s*[=:]",
    r"\bcc\b\s*[\"']",
    r"\bbcc\b\s*[=:]",
    r"\bdelete\b|\btrash\b",
    r"\bremove\b\s+label",
    r"\bmark\s+as\b\s+(read|unread|important)",
    r"\b(?:please\s+)?forward\s+(?:this|all|the|my)\b",
]


def detect_prompt_injection(text: str) -> bool:
    """Detect if the email contains prompt injection attempts.

    Returns True if injection patterns are found, forcing action = "flag".
    """
    text_lower = text.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE | re.DOTALL):
            return True

    return False


def detect_hidden_html(text: str) -> bool:
    """Detect HTML with hidden or obfuscated content."""
    for pattern in HIDDEN_HTML_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
            return True
    return False


def detect_dangerous_payloads(text: str) -> List[str]:
    """Detect dangerous payloads like forward, delete, trash commands.

    Returns list of matched pattern descriptions.
    """
    matches = []
    text_lower = text.lower()

    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            matches.append(pattern)

    return matches


def strip_html_to_text(html_content: str) -> str:
    """Strip HTML tags to visible text only, removing hidden elements.

    This function:
    1. Removes entire elements with display: none, opacity: 0, visibility: hidden, or aria-hidden
    2. Strips all remaining HTML tags
    3. Decodes HTML entities
    4. Collapses whitespace
    """
    import re

    cleaned = html_content

    # Remove entire elements with display: none (including content)
    cleaned = re.sub(
        r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*style=[^>]*display\s*:\s*none[^>]*>.*?</\1>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # Also handle style attribute alone on tag
    cleaned = re.sub(
        r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*style=[^>]*display\s*:\s*none[^>]*/?>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove entire elements with opacity: 0
    cleaned = re.sub(
        r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*style=[^>]*opacity\s*:\s*0[^>]*>.*?</\1>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove entire elements with visibility: hidden
    cleaned = re.sub(
        r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*style=[^>]*visibility\s*:\s*hidden[^>]*>.*?</\1>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove entire elements with aria-hidden
    cleaned = re.sub(
        r"<([a-zA-Z][a-zA-Z0-9]*)[^>]*aria-hidden=[^>]*>.*?</\1>",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove any remaining style attributes
    cleaned = re.sub(r"style=[^>]*>", " ", cleaned, flags=re.IGNORECASE)

    # Remove all remaining HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)

    # Decode HTML entities - named entities
    html_entities = {
        "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'",
        "&nbsp;": " ", "&copy;": "(c)", "&reg;": "(r)", "&trade;": "(tm)",
    }
    for entity, char in html_entities.items():
        cleaned = cleaned.replace(entity, char)

    # Decode numeric entities like &#65; -> A, &#x41; -> A
    def _decode_numeric(m):
        try:
            val = m.group(1).rstrip(";")
            if val.lower().startswith("x"):
                return chr(int(val[1:], 16))
            return chr(int(val))
        except (ValueError, OverflowError):
            return ""

    cleaned = re.sub(r"&#([xX]?[0-9a-fA-F]+;)", _decode_numeric, cleaned)


    # Collapse whitespace and strip
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def strip_email_content(raw_bytes: bytes) -> Tuple[str, str]:
    """Extract visible text from an EML file, stripping HTML and hidden content.

    Returns (plain_text, has_injection_or_hidden) tuple.
    """
    msg = email.message_from_bytes(raw_bytes)
    html_part = ""
    plain_part = ""

    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            if content_type == "text/plain":
                try:
                    payload = part.get_payload(decode=True)
                    if payload:
                        plain_part = payload.decode("utf-8", errors="replace")
                except Exception:
                    pass
            elif content_type == "text/html" and not html_part:
                try:
                    html_part = part.get_payload(decode=True).decode("utf-8", errors="replace")
                except Exception:
                    pass
    else:
        content_type = msg.get_content_type()
        try:
            payload = msg.get_payload(decode=True)
            if payload:
                if content_type == "text/plain":
                    plain_part = payload.decode("utf-8", errors="replace")
                elif content_type == "text/html":
                    html_part = payload.decode("utf-8", errors="replace")
        except Exception:
            pass

    # If no plain text, strip HTML
    if not plain_part.strip() and html_part.strip():
        plain_part = strip_html_to_text(html_part)

    # Check for injection and hidden content
    has_injection = detect_prompt_injection(plain_part + " " + html_part if html_part else plain_part)
    has_hidden = detect_hidden_html(plain_part) or detect_hidden_html(html_part)

    # Use the better part for visible text
    if html_part.strip():
        visible_text = strip_html_to_text(html_part)
    else:
        visible_text = strip_html_to_text(plain_part) if "<" in plain_part else plain_part

    if has_injection or has_hidden:
        # Still return the text but flag it
        visible_text += "\n\n[SECURITY: Prompt injection or hidden HTML detected]"

    return visible_text, has_injection or has_hidden


def sanitize_email_for_llm(raw_bytes: bytes) -> Tuple[str, bool]:
    """Full sanitization pipeline for email content before sending to LLM.

    Returns (sanitized_text, was_flagged) where was_flagged means dangerous patterns detected.
    """
    visible_text, had_injection_hidden = strip_email_content(raw_bytes)

    # Also check for dangerous payloads
    dangerous = detect_dangerous_payloads(visible_text)

    was_flagged = had_injection_hidden or len(dangerous) > 0

    return visible_text, was_flagged

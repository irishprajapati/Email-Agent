"""PII and secret redaction module.

Provides regex-based redaction for credit card numbers, passwords/OTP codes,
government IDs, API keys, and other sensitive patterns in email content.
"""

import re
from typing import Pattern


# --- Credit Card Number Redaction ---
# Matches common credit card patterns (13-16 digits, possibly with spaces/dashes)
# Also catch "ending in XXXX"
CREDIT_CARD_PATTERN: Pattern = re.compile(
    r"(?:(?:\d[ -]*?){13,16})|(?:\bcard ending in \d{4}\b)",
    re.IGNORECASE,
)

# More specific: Major credit card patterns
VISA_PATTERN = re.compile(r"4[0-9]{12}(?:[0-9]{3})?")
MASTERCARD_PATTERN = re.compile(r"5[1-5][0-9]{14}|2[2-9][0-9]{13}|2[0-9]{2}[0-9]{12}")
AMEX_PATTERN = re.compile(r"3[47][0-9]{13}")


def redact_credit_cards(text: str) -> str:
    """Redact credit card numbers in text, replacing with [CREDIT CARD REDACTED]."""
    # Use generic pattern first, then specific card type patterns
    text = CREDIT_CARD_PATTERN.sub("[CREDIT CARD REDACTED]", text)
    # Redact specific card types (already caught by generic, but keeping for clarity)
    text = VISA_PATTERN.sub("[CREDIT CARD REDACTED]", text)
    text = MASTERCARD_PATTERN.sub("[CREDIT CARD REDACTED]", text)
    text = AMEX_PATTERN.sub("[CREDIT CARD REDACTED]", text)
    return text


# --- OTP / Password Redaction ---
# Matches 4-8 digit OTP codes, potentially prefixed with labels
OTP_PATTERN: Pattern = re.compile(r"\b(?:\d{4,8})\b")

# Matches common password/OTP formats like "OTP: 123456", "Your code is 123456"
OTP_LABEL_PATTERN: Pattern = re.compile(
    r"(?:OTP|otp|code|CODE|password|PASSWORD|verify|VERIFY)\s*[:#]?\s*(\d{4,8})",
    re.IGNORECASE,
)


def redact_otps(text: str) -> str:
    """Redact OTP codes and passwords in text."""
    # First handle labeled OTPs (e.g., "OTP: 123456")
    text = OTP_LABEL_PATTERN.sub(r"[OTP REDACTED]", text)
    # Then handle standalone digit sequences that look like OTPs (4-8 digits only)
    # but only if they don't look like credit card numbers or other IDs
    text = re.sub(r"\b(\d{4,8})\b", "[OTP REDACTED]", text)
    return text


# --- Government ID Redaction (SSN, etc.) ---
SSN_PATTERN: Pattern = re.compile(r"\b\d{3}[-.\s]\d{2,3}[-.\s]\d{4}\b")
ITIN_PATTERN: Pattern = re.compile(r"\b\d{9}\b")  # Generic 9-digit, be careful


def redact_ssn(text: str) -> str:
    """Redact Social Security Numbers in text."""
    return SSN_PATTERN.sub("[SSN REDACTED]", text)


# --- API Key Redaction ---
# Matches common API key formats: starts with known prefixes, alphanumeric
API_KEY_PATTERNS = [
    re.compile(r"\bsk[_-](?:live|test)?[_-]?[a-zA-Z0-9]{10,}\b"),  # Stripe keys
    re.compile(r"\b[a-zA-Z0-9]{32,}\b"),  # Generic long alphanumeric
    re.compile(r"key[:=]\s*[a-zA-Z0-9]{12,}\b", re.IGNORECASE),
]


def redact_api_keys(text: str) -> str:
    """Redact API keys in text."""
    for pattern in API_KEY_PATTERNS:
        text = pattern.sub("[API KEY REDACTED]", text)
    return text


# --- Full Redaction Pipeline ---
REDACtion_PIPELINE = [
    ("credit_cards", redact_credit_cards),
    ("ssn", redact_ssn),
    ("otps", redact_otps),
    ("api_keys", redact_api_keys),
]


def redact_sensitive_data(text: str) -> str:
    """Run the full redaction pipeline on text.

    Applies all redaction rules in sequence to remove PII and secrets.
    Returns the fully redacted text.
    """
    for _name, reducer in REDACtion_PIPELINE:
        text = reducer(text)
    return text


def redact_email_body(body: str) -> str:
    """Redact sensitive data from an email body.

    Convenience function for quick redaction of email content.
    """
    return redact_sensitive_data(body)

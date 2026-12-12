import pytest
import json
from email_agent.parser import parse_eml_bytes
from email_agent.models import ParsedEmail

def test_parse_eml_bytes_basic():
    raw_bytes = b"Subject: Hello\nFrom: sender@example.com\n\nBody content"
    parsed = parse_eml_bytes(raw_bytes)
    assert parsed.subject == "Hello"
    assert parsed.sender_email == "sender@example.com"
    assert parsed.body_plain == "Body content"

def test_parse_eml_with_attachments():
    raw_bytes = b"""Subject: Attachment
From: sender@example.com
Content-Type: multipart/mixed; boundary="boundary"

--boundary
Content-Type: text/plain

Body
--boundary
Content-Type: application/pdf
Content-Disposition: attachment; filename="file.pdf"

[PDF DATA]
--boundary--"""
    parsed = parse_eml_bytes(raw_bytes)
    assert parsed.has_attachments is True
    assert parsed.body_plain == "Body"

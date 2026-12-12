"""Tests for the regex-based PII & secret redactor."""

import pytest
from email_agent.redactor import (
    redact_credit_cards,
    redact_otps,
    redact_ssn,
    redact_api_keys,
    redact_sensitive_data
)


class TestRedactor:
    """Test PII and secret redaction functions."""

    def test_redact_credit_cards(self):
        """Test harness for credit card redaction."""
        test_cases = [
            ("Your card ending in 1234 was used", "[CREDIT CARD REDACTED]"),
            ("4111111111111111", "[CREDIT CARD REDACTED]"),
            ("5555555555554444", "[CREDIT CARD REDACTED]"),
            ("378282246310005", "[CREDIT CARD REDACTED]"),
            ("This is a test no cards here", "This is a test no cards here"),
        ]

        for input_text, expected_contains in test_cases:
            result = redact_credit_cards(input_text)
            if "[" in expected_contains:
                assert expected_contains in result, (
                    f"Expected '{expected_contains}' in result '{result}' for input '{input_text}'"
                )
            else:
                assert result == expected_contains

    def test_redact_otps(self):
        """Test harness for OTP redaction."""
        test_cases = [
            ("Your OTP is 123456", "[OTP REDACTED]"),
            ("OTP: 654321", "[OTP REDACTED]"),
            ("Verify code 9876", "[OTP REDACTED]"),
            ("Your balance is $100", "Your balance is $100"),
            ("Meeting at 3pm", "Meeting at 3pm"),
        ]

        for input_text, expected_contains in test_cases:
            result = redact_otps(input_text)
            if "[" in expected_contains:
                assert expected_contains in result, (
                    f"Expected '{expected_contains}' in result '{result}' for input '{input_text}'"
                )
            else:
                assert result == expected_contains

    def test_redact_ssn(self):
        """Test harness for SSN redaction."""
        test_cases = [
            ("SSN: 123-45-6789", "[SSN REDACTED]"),
            ("123-45-6789", "[SSN REDACTED]"),
            ("My SSN is 987-65-4321", "[SSN REDACTED]"),
            ("Phone number 555-123-4567", "[SSN REDACTED]"),  # Acceptable false positive
        ]

        for input_text, expected_contains in test_cases:
            result = redact_ssn(input_text)
            if "[" in expected_contains:
                assert expected_contains in result, (
                    f"Expected '{expected_contains}' in result '{result}' for input '{input_text}'"
                )
            else:
                assert result == expected_contains

    def test_redact_api_keys(self):
        """Test harness for API key redaction."""
        test_cases = [
            ("sk_live_abc123def456", "[API KEY REDACTED]"),
            ("API key: abc123xyz789", "[API KEY REDACTED]"),
            ("Your data is safe", "Your data is safe"),
        ]

        for input_text, expected_contains in test_cases:
            result = redact_api_keys(input_text)
            if "[" in expected_contains:
                assert expected_contains in result, (
                    f"Expected '{expected_contains}' in result '{result}' for input '{input_text}'"
                )
            else:
                assert result == expected_contains

    def test_redact_sensitive_data(self):
        """Test full redaction pipeline."""
        text = "Card 4111111111111111 and SSN 123-45-6789"
        result = redact_sensitive_data(text)
        assert "[CREDIT CARD REDACTED]" in result
        assert "[SSN REDACTED]" in result

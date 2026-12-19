"""Pure MIME message construction for Gmail drafts.

Zero dependencies on Gmail API, typer, or the database.
Builds RFC 5322 compliant reply messages with proper threading headers
and base64url encoding for the Gmail API raw format.
"""

from __future__ import annotations

import base64
import uuid
from email.mime.text import MIMEText
from typing import Optional

from email_agent.models import ParsedEmail


class DraftBuilder:
    """Constructs MIME email messages for Gmail draft creation.

    All construction uses the Python standard library only. No Gmail API,
    no typer, no database dependencies.
    """

    def build_reply(
        self,
        parsed: ParsedEmail,
        reply_text: str,
        sender_email: str,
        operation_id: Optional[str] = None,
    ) -> tuple[str, str]:
        """Build a reply MIME message.

        Args:
            parsed: The original parsed email to reply to.
            reply_text: The body text of the reply.
            sender_email: The email address sending the reply (the user).
            operation_id: Internal operation ID for crash recovery correlation.
                When provided, an X-Draft-Operation-ID header is embedded so
                a reconciliation job can correlate a stuck CREATING record
                with the actual Gmail draft after a crash.

        Returns:
            (raw_base64url, message_id) — the base64url-encoded raw message
            suitable for Gmail API drafts.create, and the generated
            Message-ID value.
        """
        message_id = f"<{uuid.uuid4()}@email-agent.local>"

        # Build the message body
        body_lines = [
            reply_text,
            "",
            "---",
            "",
            "Drafted with AI assistance",
            "",
            f"Original message from: {parsed.sender}",
            f"Date: {parsed.date}",
            "",
        ]
        body = "\n".join(body_lines)

        # Determine subject with Re: prefix
        subject = parsed.subject
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"

        # Determine In-Reply-To and References for proper threading
        in_reply_to = parsed.in_reply_to or parsed.message_id
        references_parts: list[str] = []
        if parsed.references:
            references_parts.append(parsed.references)
        if parsed.in_reply_to:
            references_parts.append(parsed.in_reply_to)
        elif parsed.message_id:
            references_parts.append(parsed.message_id)
        references = " ".join(references_parts)

        # Construct the MIME message
        msg = MIMEText(body, "plain", "utf-8")
        msg["To"] = parsed.sender_email
        msg["Subject"] = subject
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = references
        msg["Message-ID"] = message_id
        if operation_id:
            msg["X-Draft-Operation-ID"] = operation_id
        msg["MIME-Version"] = "1.0"
        msg["Content-Type"] = 'text/plain; charset="utf-8"'
        msg["Content-Transfer-Encoding"] = "7bit"

        raw_bytes = msg.as_bytes()
        raw_base64url = base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("=")

        return raw_base64url, message_id

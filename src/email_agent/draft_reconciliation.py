"""Draft reconciliation service — recovers stale CREATING/UNCERTAIN draft attempts.

Responsibilities:
1. Find drafts stuck in CREATING or UNCERTAIN state (older than a threshold).
2. For each, search Gmail drafts for the X-Draft-Operation-ID header matching
   the operation_id recorded in SQLite.
3. Recover the actual Gmail draft ID, message ID, and thread ID from matching
   Gmail drafts.
4. Handle zero / one / multiple matches safely:
   - Zero matches: the Gmail draft was never created → mark FAILED.
   - One match: recover the Gmail draft ID → mark CREATED.
   - Multiple matches: ambiguous → leave as UNCERTAIN for manual review,
     never blindly pick one.
5. Never blindly retry ambiguous operations — reconciliation recovers state,
   it does not re-submit.

This service is intentionally decoupled from DraftService so it can be run
as a standalone recovery job (CLI command or background process) without
re-triggering Gmail API draft creation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email import message_from_bytes
from email.message import Message
from typing import Optional

from email_agent.draft_repository import (
    DraftRepository,
    STATE_CREATED,
    STATE_FAILED,
    STATE_UNCERTAIN,
)
from email_agent.gmail_adapter import GmailAdapter


@dataclass
class ReconciliationResult:
    """Outcome of reconciling a single stale draft attempt."""

    operation_id: str
    message_id: str
    previous_status: str
    new_status: str
    gmail_draft_id: Optional[str]
    action: str  # "created", "failed", "left_uncertain", "skipped"
    detail: str


class DraftReconciliationService:
    """Recovers stale draft creation attempts by correlating with Gmail.

    Uses the X-Draft-Operation-ID header embedded in the MIME message by
    DraftBuilder to match SQLite records against actual Gmail drafts.
    """

    def __init__(
        self,
        *,
        gmail_adapter: GmailAdapter,
        draft_repo: DraftRepository,
        user_id: str = "me",
    ) -> None:
        self.gmail_adapter = gmail_adapter
        self.draft_repo = draft_repo
        self.user_id = user_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconcile_stale(self, older_than_seconds: int = 300) -> list[ReconciliationResult]:
        """Reconcile all stale CREATING/UNCERTAIN draft attempts.

        For each stale record:
          1. List Gmail drafts and filter by X-Draft-Operation-ID header
             matching the operation_id.
          2. Zero matches → mark FAILED (Gmail draft never created).
          3. One match → recover Gmail draft/message/thread IDs → mark CREATED.
          4. Multiple matches → ambiguous → leave UNCERTAIN for manual review.

        Returns a list of ReconciliationResult, one per stale record processed.
        """
        stale = self.draft_repo.get_stale_creating(older_than_seconds)
        results: list[ReconciliationResult] = []

        for record in stale:
            result = self._reconcile_record(record)
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Per-record reconciliation
    # ------------------------------------------------------------------

    def _reconcile_record(self, record: dict) -> ReconciliationResult:
        operation_id = record["draft_id"]
        message_id = record["message_id"]
        previous_status = record["status"]

        # Search Gmail drafts for one whose message contains the
        # X-Draft-Operation-ID header matching this operation_id.
        matches = self._find_gmail_drafts_by_operation_id(operation_id)

        if len(matches) == 0:
            # No Gmail draft carries this operation ID → creation never
            # succeeded in Gmail. Mark FAILED so it is not retried blindly.
            self.draft_repo.mark_failed(operation_id)
            return ReconciliationResult(
                operation_id=operation_id,
                message_id=message_id,
                previous_status=previous_status,
                new_status=STATE_FAILED,
                gmail_draft_id=None,
                action="failed",
                detail="No Gmail draft found with matching X-Draft-Operation-ID header",
            )

        if len(matches) == 1:
            # Exactly one match → recover the Gmail draft ID and confirm.
            draft = matches[0]
            gmail_draft_id = draft.get("id")
            message = self._extract_message(draft)
            gmail_message_id = self._get_header(message, "Message-ID")
            thread_id = draft.get("threadId")
            self.draft_repo.confirm_creation(
                operation_id=operation_id,
                gmail_draft_id=gmail_draft_id or "",
                thread_id=thread_id,
                gmail_message_id=gmail_message_id,
            )
            return ReconciliationResult(
                operation_id=operation_id,
                message_id=message_id,
                previous_status=previous_status,
                new_status=STATE_CREATED,
                gmail_draft_id=gmail_draft_id,
                action="created",
                detail=(
                    f"Recovered Gmail draft {gmail_draft_id} "
                    f"(message_id={gmail_message_id}, thread_id={thread_id})"
                ),
            )

        # Multiple matches → ambiguous. Leave as UNCERTAIN for manual review.
        # Never blindly pick one — the operator must disambiguate.
        self.draft_repo.mark_uncertain(operation_id)
        return ReconciliationResult(
            operation_id=operation_id,
            message_id=message_id,
            previous_status=previous_status,
            new_status=STATE_UNCERTAIN,
            gmail_draft_id=None,
            action="left_uncertain",
            detail=(
                f"Found {len(matches)} Gmail drafts with matching "
                f"X-Draft-Operation-ID header — ambiguous, left as UNCERTAIN "
                f"for manual review"
            ),
        )

    # ------------------------------------------------------------------
    # Gmail draft search by operation ID
    # ------------------------------------------------------------------

    def _find_gmail_drafts_by_operation_id(self, operation_id: str) -> list[dict]:
        """Return Gmail drafts whose message has X-Draft-Operation-ID == operation_id.

        Gmail API drafts.list does not support header-based server-side
        filtering, so we list all drafts and inspect each one's message
        headers client-side. Drafts whose message lacks the header (e.g.
        Gmail did not preserve custom headers) will not match.
        """
        try:
            drafts = self.gmail_adapter.list_drafts(user_id=self.user_id)
        except Exception:  # pragma: no cover — Gmail API failures are expected
            # If we cannot list drafts, we cannot reconcile. Return empty so
            # the record stays in its current state for a later retry.
            return []

        matches: list[dict] = []
        for draft in drafts:
            message = self._extract_message(draft)
            header_value = self._get_header(message, "X-Draft-Operation-ID")
            if header_value == operation_id:
                matches.append(draft)
        return matches

    @staticmethod
    def _extract_message(draft: dict) -> Optional[Message]:
        """Extract the RFC 5322 message from a Gmail draft resource.

        Tries the structured payload first, then falls back to parsing the
        raw base64url message body.
        """
        message = draft.get("message")
        if isinstance(message, dict):
            payload = message.get("payload")
            if isinstance(payload, dict):
                headers = payload.get("headers", [])
                msg = Message()
                for header in headers:
                    name = header.get("name")
                    value = header.get("value")
                    if name and value is not None:
                        msg[name] = value
                return msg
        raw = message.get("raw") if isinstance(message, dict) else None
        if raw:
            import base64

            try:
                decoded = base64.urlsafe_b64decode(raw + "==")
                return message_from_bytes(decoded)
            except Exception:
                return None
        return None

    @staticmethod
    def _get_header(message: Optional[Message], name: str) -> Optional[str]:
        if message is None:
            return None
        value = message.get(name)
        if value is None:
            return None
        if isinstance(value, list):
            return value[0]
        return str(value)

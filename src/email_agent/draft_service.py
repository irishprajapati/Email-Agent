"""Gmail Draft Service — narrow interface for creating Gmail drafts.

Design principles:
1. Dependency injection — all collaborators (GmailAdapter, DraftRepository,
   LLMClient) are injected via the constructor. No internal construction.
2. LLM isolation — LLM never receives Gmail API service objects or OAuth
   credentials. Only sanitized subject/sender/body flow through.
3. No automatic sending — drafts are created via GmailAdapter.create_draft
   only. Sending, forwarding, deleting, and trashing are NOT part of this
   service or the GmailAdapter protocol.
4. Idempotency — draft lifecycle tracked in SQLite via DraftRepository state
   machine (pending -> creating -> created/failed/uncertain).
5. Architectural isolation — DraftService depends on the GmailAdapter
   protocol, never on the concrete googleapiclient Resource.
6. Persist-before-call — the creation attempt is recorded in SQLite *before*
   the Gmail API call, so a crash after the API call leaves a recoverable
   CREATING or UNCERTAIN record.
7. Identifier separation — operation_id, MIME Message-ID, Gmail draft.id,
   Gmail message.id, and threadId are all stored as distinct columns and
   never conflated.
8. No blind retry — an UNCERTAIN outcome (Gmail succeeded, SQLite failed)
   is never retried automatically; it must be reconciled via
   get_stale_creating().
"""

from __future__ import annotations

import uuid
from typing import Optional

try:
    from googleapiclient.errors import HttpError
except ImportError:  # pragma: no cover — googleapiclient is optional at import time

    class HttpError(Exception):  # type: ignore[no-redef]
        """Stand-in when googleapiclient is not installed."""

        def __init__(self, status: int, reason: str) -> None:
            self.status = status
            self.reason = reason
            super().__init__(reason)

from email_agent.draft_builder import DraftBuilder
from email_agent.draft_repository import (
    DraftRepository,
    STATE_CREATED,
    STATE_CREATING,
    STATE_FAILED,
    STATE_PENDING,
    STATE_UNCERTAIN,
)
from email_agent.gmail_adapter import GmailAdapter
from email_agent.llm import LLMClient
from email_agent.models import LLMAnalysisResult, ParsedEmail


# ---------------------------------------------------------------------------
# Error classification helpers
# ---------------------------------------------------------------------------

_AMBIGUOUS_HTTP_STATUSES = {408, 409, 429, 500, 502, 503, 504}


def _is_ambiguous_gmail_error(exc: Exception) -> bool:
    """Classify a Gmail API exception as ambiguous (UNCERTAIN) vs clear (FAILED).

    Ambiguous errors are those where the Gmail server may have processed the
    request before failing, so we cannot safely conclude the draft was *not*
    created. These should be marked UNCERTAIN and reconciled later — never
    blindly retried.

    Clear client errors (400 Bad Request, 401 Unauthorized, 403 Forbidden)
    mean the request definitely did not succeed → FAILED.

    Classification rules:
      - HttpError with status in {408, 409, 429, 500, 502, 503, 504} → ambiguous
      - HttpError with status in {400, 401, 403} → not ambiguous
      - HttpError with no status attribute (connection/transport errors) → ambiguous
      - Non-HttpError exceptions (timeouts, network errors) → ambiguous
    """
    status = getattr(exc, "status", None)
    if status is None:
        # Network/transport error without an HTTP status: ambiguous
        return True
    try:
        status_int = int(status)
    except (TypeError, ValueError):
        return True
    if status_int in _AMBIGUOUS_HTTP_STATUSES:
        return True
    if status_int in {400, 401, 403}:
        return False
    # 4xx client errors other than 400/401/403 are treated as ambiguous
    # (e.g. 404 Not Found could mean the draft is partially created).
    if 400 <= status_int < 500:
        return True
    return True


class DraftCreationResult:
    """Outcome of a create_draft attempt."""

    def __init__(
        self,
        *,
        draft_id: Optional[str],
        status: str,
        message_id: str,
        thread_id: str,
        error: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> None:
        self.draft_id = draft_id
        self.status = status
        self.message_id = message_id
        self.thread_id = thread_id
        self.error = error
        self.operation_id = operation_id


class DraftService:
    """Service for creating Gmail drafts with full security pipeline.

    Depends on injected abstractions only:
    - GmailAdapter (protocol): creates/fetches drafts via Gmail API.
    - DraftRepository: tracks draft lifecycle state in SQLite.
    - LLMClient: classifies email content (never sees Gmail API objects).

    Critical invariants:
    - The LLM never receives Gmail API service objects or OAuth credentials.
    - Only sanitized text flows through the LLM pipeline.
    - Draft creation goes through GmailAdapter.create_draft only — no send.
    - Idempotency via DraftRepository state machine.
    - The creation attempt is persisted in SQLite before the Gmail API call.
    - An uncertain outcome (Gmail succeeded, SQLite failed) is never
      blindly retried.
    """

    def __init__(
        self,
        *,
        gmail_adapter: GmailAdapter,
        draft_repo: DraftRepository,
        llm_client: LLMClient,
        user_email: str,
    ) -> None:
        self.gmail_adapter = gmail_adapter
        self.draft_repo = draft_repo
        self.llm_client = llm_client
        self.user_email = user_email
        self._builder = DraftBuilder()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_draft(
        self,
        message: ParsedEmail,
        analysis: LLMAnalysisResult,
        user_email: Optional[str] = None,
    ) -> DraftCreationResult:
        """Create a Gmail draft for a reply action.

        Args:
            message: The parsed original email to reply to.
            analysis: The LLM analysis result (must have action == "reply").
            user_email: The email address sending the reply. Defaults to the
                user_email configured at construction time.

        Returns:
            DraftCreationResult with draft_id, status, message_id, thread_id,
            operation_id, and optional error.

        Lifecycle:
            1. Idempotency check — skip if already created.
            2. Action check — only reply actions proceed.
            3. Build MIME message (pure construction, no Gmail API).
            4. Generate operation_id (separate from MIME Message-ID).
            5. Persist-before-call: reserve CREATING in SQLite.
            6. Call Gmail API (isolated try block).
            7. If Gmail succeeds: persist gmail_draft_id in SQLite
               (isolated try block). On SQLite failure → UNCERTAIN.
            8. If Gmail fails: mark FAILED.
        """
        sender_email = user_email or self.user_email

        # Idempotency: skip if already processed to created
        existing_status = self.draft_repo.get_draft_status(message.message_id)
        if existing_status == STATE_CREATED:
            return DraftCreationResult(
                draft_id=None,
                status="skipped",
                message_id=message.message_id,
                thread_id=message.thread_id,
                error="Already processed",
            )

        # Only create drafts for reply actions
        if analysis.action.value != "reply":
            return DraftCreationResult(
                draft_id=None,
                status="skipped",
                message_id=message.message_id,
                thread_id=message.thread_id,
                error=f"Not a reply action: {analysis.action.value}",
            )

        # Generate an operation_id separate from the MIME Message-ID and
        # from any Gmail draft ID. This is the internal key for this
        # creation attempt.
        operation_id = str(uuid.uuid4())

        # Build the MIME message (pure construction, no Gmail API).
        # Returns (raw_base64url, mime_message_id) — mime_message_id is the
        # MIME Message-ID header value, NOT a Gmail draft ID.
        # operation_id is embedded as X-Draft-Operation-ID header so that a
        # reconciliation job can correlate a stuck CREATING record with the
        # actual Gmail draft after a crash.
        raw_base64url, mime_message_id = self._builder.build_reply(
            parsed=message,
            reply_text=analysis.reply_text or "",
            sender_email=sender_email,
            operation_id=operation_id,
        )

        # Persist-before-call: atomically reserve CREATING in SQLite before
        # any Gmail API call. If another process already reserved this
        # operation_id, we bail out (concurrency safety).
        reserved = self.draft_repo.reserve_creation(
            operation_id=operation_id,
            gmail_message_id=message.message_id,
            user_id="me",
            mime_message_id=mime_message_id,
            subject=message.subject,
            to_address=message.sender_email,
        )
        if not reserved:
            return DraftCreationResult(
                draft_id=None,
                status="skipped",
                message_id=message.message_id,
                thread_id=message.thread_id,
                error="A creation attempt for this message is already in flight",
                operation_id=operation_id,
            )

        # ------------------------------------------------------------------
        # Step 6: Call the Gmail API. This is isolated in its own try block
        # so that a Gmail API failure does not touch SQLite beyond the
        # already-reserved CREATING row.
        # ------------------------------------------------------------------
        gmail_draft_id: Optional[str] = None
        try:
            gmail_draft_id = self.gmail_adapter.create_draft("me", raw_base64url)
        except Exception as exc:  # noqa: BLE001 — Gmail API failures are expected
            # Classify the error: ambiguous errors (server-side, network,
            # transient) → UNCERTAIN (may have succeeded, reconcile later).
            # Clear client errors (400/401/403) → FAILED.
            if _is_ambiguous_gmail_error(exc):
                self.draft_repo.mark_uncertain(operation_id)
                return DraftCreationResult(
                    draft_id=None,
                    status=STATE_UNCERTAIN,
                    message_id=message.message_id,
                    thread_id=message.thread_id,
                    error=f"Ambiguous Gmail API error — may have created draft: {exc}",
                    operation_id=operation_id,
                )
            # Gmail API call failed unambiguously. Mark FAILED and do not
            # retry — the caller decides whether to retry.
            self.draft_repo.mark_failed(operation_id)
            return DraftCreationResult(
                draft_id=None,
                status="failed",
                message_id=message.message_id,
                thread_id=message.thread_id,
                error=str(exc),
                operation_id=operation_id,
            )

        # ------------------------------------------------------------------
        # Step 7: Gmail API succeeded. Now persist the real Gmail draft ID
        # to SQLite in a separate try block. If SQLite fails here, the draft
        # exists in Gmail but we cannot confirm it locally — mark UNCERTAIN
        # and never blindly retry.
        # ------------------------------------------------------------------
        try:
            self.draft_repo.confirm_creation(
                operation_id=operation_id,
                gmail_draft_id=gmail_draft_id,
                thread_id=message.thread_id,
                gmail_message_id=message.message_id,
            )
        except Exception as exc:  # noqa: BLE001 — SQLite failures are expected
            # SQLite persistence failed after Gmail succeeded. The draft may
            # exist in Gmail. Mark UNCERTAIN so a reconciliation job can
            # inspect it later. Never blindly retry.
            self.draft_repo.mark_uncertain(
                operation_id, gmail_draft_id=gmail_draft_id
            )
            return DraftCreationResult(
                draft_id=gmail_draft_id,
                status=STATE_UNCERTAIN,
                message_id=message.message_id,
                thread_id=message.thread_id,
                error=f"Gmail draft created but SQLite persistence failed: {exc}",
                operation_id=operation_id,
            )

        return DraftCreationResult(
            draft_id=gmail_draft_id,
            status="created",
            message_id=message.message_id,
            thread_id=message.thread_id,
            operation_id=operation_id,
        )

    # ------------------------------------------------------------------
    # Reconciliation helper — exposed so CLI or a background job can
    # recover stale CREATING/UNCERTAIN attempts. Never auto-retries.
    # ------------------------------------------------------------------

    def get_stale_creating(self, older_than_seconds: int = 300) -> list[dict]:
        """Return drafts stuck in CREATING for manual reconciliation.

        These are attempts where the Gmail API may or may not have been
        called, and the outcome was never confirmed.  A reconciliation job
        should inspect each record and decide what to do — but never
        blindly retry.
        """
        return self.draft_repo.get_stale_creating(older_than_seconds)

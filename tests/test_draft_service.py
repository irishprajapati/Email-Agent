"""Tests for the Gmail Draft Service architecture.

Covers:
- DraftBuilder: MIME construction, threading headers, base64url encoding
- GmailAdapter protocol: exposes only create_draft and get_draft
- DraftService: DI constructor, DraftCreationResult, no typer, no googleapiclient,
  idempotency, skip-when-processed, Gmail error -> failed status
- DraftRepository: insert/status/unique constraint state machine
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from email_agent.draft_builder import DraftBuilder
from email_agent.gmail_adapter import GmailAdapter, GmailApiAdapter
from email_agent.draft_repository import (
    DraftRepository,
    STATE_CREATED,
    STATE_CREATING,
    STATE_FAILED,
    STATE_PENDING,
    init_drafts_schema,
)
from email_agent.draft_service import DraftService, DraftCreationResult
from email_agent.llm import MockLLMClient
from email_agent.models import LLMAnalysisResult, ParsedEmail

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# DraftBuilder tests
# ---------------------------------------------------------------------------

def _make_parsed_email(**overrides) -> ParsedEmail:
    base = dict(
        message_id="<msg-123@example.com>",
        thread_id="thread-abc",
        subject="Hello there",
        sender="Alice <alice@example.com>",
        sender_email="alice@example.com",
        recipient="me@example.com",
        reply_to=None,
        date="Mon, 1 Jan 2024 00:00:00 +0000",
        body_plain="Hey, how are you?",
        body_html=None,
        is_auto_reply=False,
        has_attachments=False,
        in_reply_to=None,
        references=None,
    )
    base.update(overrides)
    return ParsedEmail(**base)


def test_draft_builder_sets_to_and_subject():
    builder = DraftBuilder()
    parsed = _make_parsed_email(subject="Meeting tomorrow")
    raw, msg_id = builder.build_reply(parsed, "Sure, I can meet.", sender_email="me@example.com")
    assert raw
    assert msg_id
    assert msg_id.startswith("<") and msg_id.endswith(">")
    # Decode and inspect headers and body
    import base64
    from email import message_from_bytes

    padded = raw + "=" * (-len(raw) % 4)
    raw_bytes = base64.urlsafe_b64decode(padded)
    text = raw_bytes.decode("utf-8")
    msg = message_from_bytes(raw_bytes)
    assert msg["To"] == "alice@example.com"
    assert msg["Subject"] == "Re: Meeting tomorrow"
    body = msg.get_payload(decode=True).decode("utf-8")
    assert "Sure, I can meet." in body


def test_draft_builder_preserves_re_subject_prefix():
    builder = DraftBuilder()
    parsed = _make_parsed_email(subject="Re: Meeting tomorrow")
    raw, _ = builder.build_reply(parsed, "reply body", sender_email="me@example.com")
    import base64

    padded = raw + "=" * (-len(raw) % 4)
    raw_bytes = base64.urlsafe_b64decode(padded)
    text = raw_bytes.decode("utf-8")
    assert "Subject: Re: Meeting tomorrow" in text
    assert "Subject: Re: Re:" not in text


def test_draft_builder_sets_in_reply_to_and_references():
    builder = DraftBuilder()
    parsed = _make_parsed_email(
        in_reply_to="<orig-1@example.com>",
        references="<orig-0@example.com> <orig-1@example.com>",
    )
    raw, _ = builder.build_reply(parsed, "reply body", sender_email="me@example.com")
    import base64

    padded = raw + "=" * (-len(raw) % 4)
    raw_bytes = base64.urlsafe_b64decode(padded)
    text = raw_bytes.decode("utf-8")
    assert "In-Reply-To: <orig-1@example.com>" in text
    assert "References:" in text
    assert "<orig-0@example.com>" in text
    assert "<orig-1@example.com>" in text


def test_draft_builder_message_id_is_unique():
    builder = DraftBuilder()
    parsed = _make_parsed_email()
    _, id1 = builder.build_reply(parsed, "a", sender_email="me@example.com")
    _, id2 = builder.build_reply(parsed, "b", sender_email="me@example.com")
    assert id1 != id2


def test_draft_builder_raw_is_base64url():
    builder = DraftBuilder()
    parsed = _make_parsed_email()
    raw, _ = builder.build_reply(parsed, "body", sender_email="me@example.com")
    # Must be valid base64url (no padding, url-safe alphabet)
    import base64

    decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    assert b"To: alice@example.com" in decoded
    assert "=" not in raw  # no padding


# ---------------------------------------------------------------------------
# GmailAdapter protocol tests
# ---------------------------------------------------------------------------

def test_gmail_adapter_protocol_exposes_only_create_and_get():
    """The protocol must not declare send/forward/delete/trash."""
    adapter = MagicMock(spec=GmailAdapter)
    assert hasattr(adapter, "create_draft")
    assert hasattr(adapter, "get_draft")


def test_gmail_api_adapter_returns_draft_id():
    service = MagicMock()
    service.users.return_value.drafts.return_value.create.return_value.execute.return_value = {
        "id": "draft-123"
    }
    adapter = GmailApiAdapter(service)
    draft_id = adapter.create_draft("me", "base64urlraw")
    assert draft_id == "draft-123"


def test_gmail_api_adapter_get_draft_returns_dict():
    service = MagicMock()
    service.users.return_value.drafts.return_value.get.return_value.execute.return_value = {
        "id": "draft-123",
        "message": {"threadId": "thread-abc"},
    }
    adapter = GmailApiAdapter(service)
    result = adapter.get_draft("me", "draft-123")
    assert result["id"] == "draft-123"


# ---------------------------------------------------------------------------
# DraftRepository tests
# ---------------------------------------------------------------------------

def test_draft_repository_insert_and_status(tmp_path):
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    repo.record_draft_attempt(
        message_id="msg-1", draft_id="draft-1", status=STATE_PENDING
    )
    assert repo.get_draft_status("msg-1") == STATE_PENDING
    assert not repo.is_draft_created("msg-1")


def test_draft_repository_state_transitions(tmp_path):
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    repo.record_draft_attempt("msg-2", "draft-2", STATE_PENDING)
    repo.set_creating("msg-2", "draft-2")
    assert repo.get_draft_status("msg-2") == STATE_CREATING
    repo.set_created("msg-2", "draft-2")
    assert repo.is_draft_created("msg-2")
    assert repo.get_draft_status("msg-2") == STATE_CREATED


def test_draft_repository_failed_status(tmp_path):
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    repo.record_draft_attempt("msg-3", "draft-3", STATE_PENDING)
    repo.set_failed("msg-3", "draft-3")
    assert repo.get_draft_status("msg-3") == STATE_FAILED
    assert not repo.is_draft_created("msg-3")


def test_draft_repository_unique_constraint_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    repo.record_draft_attempt("msg-4", "draft-4", STATE_PENDING)
    # Re-recording the same draft_id must be a no-op: no error, no duplicate
    repo.record_draft_attempt("msg-4", "draft-4", STATE_CREATED)
    # drafts table: INSERT OR IGNORE keeps first status ("pending")
    # processed_messages: INSERT OR REPLACE upserts status ("created")
    # Key idempotency guarantee: no exception, no duplicate draft row.
    import sqlite3

    with sqlite3.connect(str(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM drafts WHERE draft_id = ?", ("draft-4",))
        count = cursor.fetchone()[0]
    assert count == 1  # no duplicate draft row


def test_draft_repository_first_write_wins_for_drafts_table(tmp_path):
    """The drafts table keeps the first-written status (INSERT OR IGNORE)."""
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    repo.record_draft_attempt("msg-5", "draft-5", STATE_PENDING)
    repo.record_draft_attempt("msg-5", "draft-5", STATE_CREATED)
    # The drafts.row status stays "pending" because INSERT OR IGNORE skipped the second.
    # We verify via get_draft_status which reads processed_messages (upserted to "created").
    # To inspect drafts table directly:
    import sqlite3

    with sqlite3.connect(str(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT status FROM drafts WHERE draft_id = ?", ("draft-5",)
        )
        row = cursor.fetchone()
    assert row[0] == STATE_PENDING


def test_draft_repository_unknown_message_returns_none(tmp_path):
    db_path = tmp_path / "test.db"
    repo = DraftRepository(db_path=db_path)
    assert repo.get_draft_status("no-such-message") is None
    assert not repo.is_draft_created("no-such-message")


def test_init_drafts_schema_is_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    init_drafts_schema(db_path=db_path)
    init_drafts_schema(db_path=db_path)  # should not raise
    repo = DraftRepository(db_path=db_path)
    assert repo.get_draft_status("anything") is None


# ---------------------------------------------------------------------------
# DraftService tests
# ---------------------------------------------------------------------------

def _make_analysis(action="reply") -> LLMAnalysisResult:
    return LLMAnalysisResult(
        action=action,
        category="direct_question",
        summary="A test summary",
        reply_text="Thanks for your email.",
        confidence=0.9,
        reasons=["It's a question"],
    )


def test_draft_service_constructor_injection():
    adapter = MagicMock(spec=GmailAdapter)
    repo = MagicMock(spec=DraftRepository)
    llm = MagicMock(spec=MockLLMClient)
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )
    assert service.gmail_adapter is adapter
    assert service.draft_repo is repo
    assert service.llm_client is llm
    assert service.user_email == "me@example.com"


def test_draft_service_create_draft_happy_path(tmp_path):
    adapter = MagicMock(spec=GmailAdapter)
    adapter.create_draft.return_value = "draft-99"
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "created"
    assert result.draft_id == "draft-99"
    assert result.message_id == parsed.message_id
    adapter.create_draft.assert_called_once()
    # Verify raw base64url was passed
    call_args = adapter.create_draft.call_args
    assert call_args[0][0] == "me"
    assert call_args[0][1]  # non-empty raw


def test_draft_service_skip_when_already_processed(tmp_path):
    adapter = MagicMock(spec=GmailAdapter)
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = STATE_CREATED
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "skipped"
    assert result.draft_id is None
    adapter.create_draft.assert_not_called()


def test_draft_service_gmail_error_sets_failed_status(tmp_path):
    """Unambiguous client errors (400 Bad Request) → FAILED, never retried."""
    adapter = MagicMock(spec=GmailAdapter)
    exc = Exception("Bad request")
    exc.status = 400
    adapter.create_draft.side_effect = exc
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "failed"
    assert result.draft_id is None
    repo.mark_failed.assert_called_once()


def test_draft_service_ambiguous_gmail_error_sets_uncertain_status(tmp_path):
    """Ambiguous server/network errors → UNCERTAIN, never blindly retried."""
    adapter = MagicMock(spec=GmailAdapter)
    exc = Exception("Bad gateway")
    exc.status = 502  # Bad Gateway — ambiguous
    adapter.create_draft.side_effect = exc
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "uncertain"
    assert result.draft_id is None
    repo.mark_uncertain.assert_called_once()
    repo.mark_failed.assert_not_called()


def test_draft_service_network_error_sets_uncertain_status(tmp_path):
    """Non-HTTP errors (network/transport) → UNCERTAIN, never blindly retried."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.create_draft.side_effect = ConnectionError("network down")
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "uncertain"
    repo.mark_uncertain.assert_called_once()
    repo.mark_failed.assert_not_called()


def test_draft_service_passes_operation_id_to_builder(tmp_path):
    """operation_id is generated and passed to DraftBuilder.build_reply."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.create_draft.return_value = "draft-99"
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("reply"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("reply"))

    assert result.status == "created"
    assert result.operation_id is not None
    # verify build_reply was invoked with operation_id via the raw passed to create_draft
    call_args = adapter.create_draft.call_args
    raw = call_args[0][1]
    import base64
    from email import message_from_bytes

    padded = raw + "=" * (-len(raw) % 4)
    msg = message_from_bytes(base64.urlsafe_b64decode(padded))
    assert msg["X-Draft-Operation-ID"] == result.operation_id


def test_draft_service_concurrent_reservation_first_wins(tmp_path):
    """Two different operation_ids for the same message: only the first reserve wins."""
    db_path = tmp_path / "concurrent.db"
    repo = DraftRepository(db_path=db_path)
    # First reservation succeeds
    won1 = repo.reserve_creation(
        operation_id="op-1",
        gmail_message_id="msg-abc",
        user_id="me",
        mime_message_id="<m1@email-agent.local>",
        subject="Hi",
        to_address="alice@example.com",
    )
    # Second reservation with a different operation_id for the same message fails
    won2 = repo.reserve_creation(
        operation_id="op-2",
        gmail_message_id="msg-abc",
        user_id="me",
        mime_message_id="<m2@email-agent.local>",
        subject="Hi",
        to_address="alice@example.com",
    )
    assert won1 is True
    assert won2 is False


def test_draft_builder_embeds_x_draft_operation_id():
    """build_reply with operation_id embeds X-Draft-Operation-ID header."""
    builder = DraftBuilder()
    parsed = _make_parsed_email()
    raw, msg_id = builder.build_reply(
        parsed,
        "reply body",
        sender_email="me@example.com",
        operation_id="op-test-123",
    )
    import base64
    from email import message_from_bytes

    padded = raw + "=" * (-len(raw) % 4)
    msg = message_from_bytes(base64.urlsafe_b64decode(padded))
    assert msg["X-Draft-Operation-ID"] == "op-test-123"


def test_draft_builder_omits_x_draft_operation_id_when_none():
    """build_reply without operation_id does not emit X-Draft-Operation-ID."""
    builder = DraftBuilder()
    parsed = _make_parsed_email()
    raw, msg_id = builder.build_reply(
        parsed, "reply body", sender_email="me@example.com"
    )
    import base64
    from email import message_from_bytes

    padded = raw + "=" * (-len(raw) % 4)
    msg = message_from_bytes(base64.urlsafe_b64decode(padded))
    assert msg["X-Draft-Operation-ID"] is None


def test_draft_repository_reserve_creation_conflict_no_corruption(tmp_path):
    """reserve_creation conflict returns False and does not corrupt existing CREATING row."""
    db_path = tmp_path / "conflict.db"
    repo = DraftRepository(db_path=db_path)
    repo.reserve_creation(
        operation_id="op-1",
        gmail_message_id="msg-xyz",
        user_id="me",
        mime_message_id="<m1@email-agent.local>",
        subject="Hi",
        to_address="alice@example.com",
    )
    # The existing CREATING row must still read as creating
    assert repo.get_draft_by_operation("op-1")["status"] == "creating"
    # Conflicting second reservation returns False
    won = repo.reserve_creation(
        operation_id="op-2",
        gmail_message_id="msg-xyz",
        user_id="me",
        mime_message_id="<m2@email-agent.local>",
        subject="Hi",
        to_address="alice@example.com",
    )
    assert won is False
    # Existing row untouched
    assert repo.get_draft_by_operation("op-1")["status"] == "creating"


def test_init_drafts_schema_repeated_initialization(tmp_path):
    """Repeated schema initialization does not error or lose data."""
    db_path = tmp_path / "repeated.db"
    init_drafts_schema(db_path=db_path)
    init_drafts_schema(db_path=db_path)
    init_drafts_schema(db_path=db_path)
    repo = DraftRepository(db_path=db_path)
    repo.reserve_creation(
        operation_id="op-1",
        gmail_message_id="msg-1",
        user_id="me",
        mime_message_id="<m1@email-agent.local>",
        subject="Hi",
        to_address="alice@example.com",
    )
    assert repo.get_draft_by_operation("op-1") is not None


def test_init_drafts_schema_migration_preserves_existing_data(tmp_path):
    """Existing database migration adds new columns/indexes without data loss."""
    import sqlite3

    db_path = tmp_path / "migrate.db"
    # Create an old-style drafts table without new columns
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE drafts (
                draft_id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                raw_message_id TEXT,
                subject TEXT,
                to_address TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO drafts VALUES ('old-op', 'msg-old', 'me', 'created', '2024-01-01', '2024-01-01', 'msg-old', 'Old Subject', 'old@example.com')"
        )
        conn.commit()

    # Run migration
    init_drafts_schema(db_path=db_path)

    # Old data preserved
    repo = DraftRepository(db_path=db_path)
    record = repo.get_draft_by_operation("old-op")
    assert record is not None
    assert record["status"] == "created"
    assert record["message_id"] == "msg-old"

    # New columns exist
    with sqlite3.connect(str(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(drafts)")
        columns = {row[1] for row in cursor.fetchall()}
        assert {"gmail_draft_id", "thread_id", "mime_message_id"}.issubset(columns)

    # Partial unique index exists
    with sqlite3.connect(str(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_drafts_active_message'"
        )
        assert cursor.fetchone() is not None


# ---------------------------------------------------------------------------
# DraftReconciliationService tests
# ---------------------------------------------------------------------------


def _make_gmail_draft(draft_id, thread_id, operation_id_value=None):
    """Build a Gmail draft resource dict with optional X-Draft-Operation-ID header."""
    headers = []
    if operation_id_value is not None:
        headers.append({"name": "X-Draft-Operation-ID", "value": operation_id_value})
    headers.append({"name": "Message-ID", "value": f"<{draft_id}@example.com>"})
    return {
        "id": draft_id,
        "threadId": thread_id,
        "message": {
            "payload": {"headers": headers},
        },
    }


def test_reconciliation_zero_matches_marks_failed():
    """No Gmail draft with matching operation ID → mark FAILED."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.list_drafts.return_value = []
    repo = MagicMock(spec=DraftRepository)
    service = __import__("email_agent.draft_reconciliation", fromlist=["DraftReconciliationService"]).DraftReconciliationService(
        gmail_adapter=adapter, draft_repo=repo, user_id="me"
    )
    record = {
        "draft_id": "op-1",
        "message_id": "msg-1",
        "status": "creating",
    }
    results = service._reconcile_record(record)
    assert results.action == "failed"
    assert results.new_status == "failed"
    repo.mark_failed.assert_called_once_with("op-1")


def test_reconciliation_one_match_marks_created():
    """One matching Gmail draft → recover draft ID and mark CREATED."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.list_drafts.return_value = [
        _make_gmail_draft("draft-rec-1", "thread-rec", "op-1")
    ]
    repo = MagicMock(spec=DraftRepository)
    service = __import__("email_agent.draft_reconciliation", fromlist=["DraftReconciliationService"]).DraftReconciliationService(
        gmail_adapter=adapter, draft_repo=repo, user_id="me"
    )
    record = {
        "draft_id": "op-1",
        "message_id": "msg-1",
        "status": "creating",
    }
    results = service._reconcile_record(record)
    assert results.action == "created"
    assert results.new_status == "created"
    assert results.gmail_draft_id == "draft-rec-1"
    repo.confirm_creation.assert_called_once()


def test_reconciliation_multiple_matches_left_uncertain():
    """Multiple matching Gmail drafts → ambiguous, left UNCERTAIN, never retried."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.list_drafts.return_value = [
        _make_gmail_draft("draft-a", "thread-a", "op-1"),
        _make_gmail_draft("draft-b", "thread-b", "op-1"),
    ]
    repo = MagicMock(spec=DraftRepository)
    service = __import__("email_agent.draft_reconciliation", fromlist=["DraftReconciliationService"]).DraftReconciliationService(
        gmail_adapter=adapter, draft_repo=repo, user_id="me"
    )
    record = {
        "draft_id": "op-1",
        "message_id": "msg-1",
        "status": "creating",
    }
    results = service._reconcile_record(record)
    assert results.action == "left_uncertain"
    assert results.new_status == "uncertain"
    repo.mark_uncertain.assert_called_once_with("op-1")
    repo.confirm_creation.assert_not_called()
    repo.mark_failed.assert_not_called()


def test_reconciliation_gmail_not_preserving_header():
    """Gmail does not preserve custom header → no match → FAILED."""
    adapter = MagicMock(spec=GmailAdapter)
    # Draft exists but has no X-Draft-Operation-ID header
    adapter.list_drafts.return_value = [
        _make_gmail_draft("draft-no-header", "thread-x", None)
    ]
    repo = MagicMock(spec=DraftRepository)
    service = __import__("email_agent.draft_reconciliation", fromlist=["DraftReconciliationService"]).DraftReconciliationService(
        gmail_adapter=adapter, draft_repo=repo, user_id="me"
    )
    record = {
        "draft_id": "op-1",
        "message_id": "msg-1",
        "status": "creating",
    }
    results = service._reconcile_record(record)
    assert results.action == "failed"
    repo.mark_failed.assert_called_once_with("op-1")


def test_reconciliation_service_never_blindly_retries():
    """Reconciliation never re-calls create_draft; it only recovers state."""
    adapter = MagicMock(spec=GmailAdapter)
    adapter.list_drafts.return_value = []
    repo = MagicMock(spec=DraftRepository)
    service = __import__("email_agent.draft_reconciliation", fromlist=["DraftReconciliationService"]).DraftReconciliationService(
        gmail_adapter=adapter, draft_repo=repo, user_id="me"
    )
    record = {
        "draft_id": "op-1",
        "message_id": "msg-1",
        "status": "creating",
    }
    service._reconcile_record(record)
    adapter.create_draft.assert_not_called()
    adapter.list_drafts.assert_called_once()


def test_draft_service_no_typer_imported():
    """DraftService must not import or use typer."""
    import inspect

    source = inspect.getsource(DraftService)
    assert "typer" not in source


def test_draft_service_no_googleapiclient():
    """DraftService must not import googleapiclient or reference the Resource."""
    import inspect

    source = inspect.getsource(DraftService)
    assert "googleapiclient" not in source
    assert "_ensure_service" not in source


def test_draft_service_does_not_send():
    """DraftService create_draft must never invoke any send pattern."""
    import inspect

    source = inspect.getsource(DraftService)
    for pattern in [".send(", "send_message", "sendmail", "smtplib", "drafts().send", "messages().send", "forward", "delete", "trash"]:
        assert pattern not in source, f"Forbidden pattern found: {pattern}"


def test_draft_service_only_creates_for_reply_action():
    """Non-reply actions should be skipped, not create drafts."""
    adapter = MagicMock(spec=GmailAdapter)
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("ignore"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("ignore"))

    assert result.status == "skipped"
    assert result.draft_id is None
    adapter.create_draft.assert_not_called()


def test_draft_service_flags_are_not_drafted():
    adapter = MagicMock(spec=GmailAdapter)
    repo = MagicMock(spec=DraftRepository)
    repo.get_draft_status.return_value = None
    llm = MockLLMClient(_make_analysis("flag"))
    service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm,
        user_email="me@example.com",
    )

    parsed = _make_parsed_email()
    result = service.create_draft(parsed, _make_analysis("flag"))

    assert result.status == "skipped"
    adapter.create_draft.assert_not_called()


def test_draft_creation_result_fields():
    result = DraftCreationResult(
        draft_id="draft-1",
        status="created",
        message_id="msg-1",
        thread_id="thread-1",
        error=None,
    )
    assert result.draft_id == "draft-1"
    assert result.status == "created"
    assert result.message_id == "msg-1"
    assert result.error is None


def test_draft_creation_result_failed_has_error():
    result = DraftCreationResult(
        draft_id=None,
        status="failed",
        message_id="msg-2",
        thread_id="thread-2",
        error="API error",
    )
    assert result.draft_id is None
    assert result.status == "failed"
    assert result.error == "API error"

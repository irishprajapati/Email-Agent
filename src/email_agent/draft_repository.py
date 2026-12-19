"""DraftRepository — SQLite persistence for the draft state machine.

Manages draft lifecycle states (pending -> creating -> created/failed/uncertain)
and guarantees idempotency via UNIQUE constraints.

Identifier separation (non-negotiable):
- operation_id:    internal UUID tracking this creation attempt  (drafts.draft_id)
- mime_message_id: MIME Message-ID header value                  (drafts.mime_message_id)
- gmail_draft_id:  Gmail draft ID returned by the API            (drafts.gmail_draft_id)
- gmail_message_id: Gmail message ID of the original message     (drafts.message_id)
- thread_id:       Gmail thread ID                               (drafts.thread_id)

The drafts table uses operation_id as its primary key. The gmail_draft_id
column is NULL until the Gmail API call succeeds, at which point it is
filled in. A partial unique index (idx_drafts_active_message) prevents
multiple active attempts (creating/created/uncertain) for the same message.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from email_agent.config import BASE_DIR

DEFAULT_DB_PATH = BASE_DIR / "email_agent.db"

# Draft state machine states
STATE_PENDING = "pending"
STATE_CREATING = "creating"
STATE_CREATED = "created"
STATE_FAILED = "failed"
STATE_UNCERTAIN = "uncertain"


def init_drafts_schema(db_path: Optional[Path] = None) -> None:
    """Initialize the drafts table and add status column to processed_messages.

    Safe to run multiple times. Existing databases without the new columns
    or indexes get them added via ALTER TABLE and CREATE INDEX; existing
    data is preserved.
    """
    target_path = db_path or DEFAULT_DB_PATH
    with sqlite3.connect(str(target_path)) as conn:
        cursor = conn.cursor()

        # Ensure processed_messages exists (may have been created by db.init_db)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_messages (
                message_id TEXT PRIMARY KEY,
                processed_at TEXT NOT NULL,
                action TEXT NOT NULL,
                draft_id TEXT,
                status TEXT
            )
            """
        )

        # Add status column to processed_messages if missing
        cursor.execute("PRAGMA table_info(processed_messages)")
        columns = {row[1] for row in cursor.fetchall()}
        if "status" not in columns:
            cursor.execute(
                "ALTER TABLE processed_messages ADD COLUMN status TEXT"
            )

        # Create the drafts table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS drafts (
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

        # Migration: add new identifier columns to existing drafts tables
        cursor.execute("PRAGMA table_info(drafts)")
        draft_columns = {row[1] for row in cursor.fetchall()}
        if "gmail_draft_id" not in draft_columns:
            cursor.execute("ALTER TABLE drafts ADD COLUMN gmail_draft_id TEXT")
        if "thread_id" not in draft_columns:
            cursor.execute("ALTER TABLE drafts ADD COLUMN thread_id TEXT")
        if "mime_message_id" not in draft_columns:
            cursor.execute("ALTER TABLE drafts ADD COLUMN mime_message_id TEXT")

        # Partial unique index: prevent duplicate active attempts (creating, created, uncertain) for same message
        cursor.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_drafts_active_message
            ON drafts(message_id)
            WHERE status IN ('creating', 'created', 'uncertain')
            """
        )

        conn.commit()


class DraftRepository:
    """Repository for draft lifecycle state management and idempotency.

    All draft state transitions go through this repository:
      pending -> creating -> created/failed/uncertain

    Idempotency is guaranteed by:
      - UNIQUE constraint on drafts.draft_id (operation_id)
      - Partial UNIQUE index idx_drafts_active_message on drafts(message_id) for active states
      - UNIQUE constraint on processed_messages.message_id (PRIMARY KEY)
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        init_drafts_schema(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # Persist-before-call: record CREATING before the Gmail API call
    # ------------------------------------------------------------------

    def record_draft_attempt(
        self,
        message_id: str,
        draft_id: str,
        status: str = STATE_PENDING,
        user_id: str = "me",
        subject: Optional[str] = None,
        to_address: Optional[str] = None,
        mime_message_id: Optional[str] = None,
        gmail_draft_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> None:
        """Record a draft attempt in the drafts table.

        Uses INSERT OR IGNORE on the draft_id UNIQUE constraint so that
        re-recording the same operation_id is a no-op (idempotent).

        Also upserts a status row into processed_messages for the message.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR IGNORE INTO drafts
                    (draft_id, message_id, user_id, status, created_at, updated_at,
                     raw_message_id, subject, to_address, gmail_draft_id, thread_id, mime_message_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft_id,
                    message_id,
                    user_id,
                    status,
                    now,
                    now,
                    mime_message_id or message_id,
                    subject,
                    to_address,
                    gmail_draft_id,
                    thread_id,
                    mime_message_id,
                ),
            )
            # Upsert the message status row
            cursor.execute(
                """
                INSERT OR REPLACE INTO processed_messages
                    (message_id, processed_at, action, draft_id, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (message_id, now, "reply", draft_id, status),
            )
            conn.commit()

    def reserve_creation(
        self,
        operation_id: str,
        gmail_message_id: str,
        user_id: str = "me",
        mime_message_id: Optional[str] = None,
        subject: Optional[str] = None,
        to_address: Optional[str] = None,
    ) -> bool:
        """Atomically reserve a creation attempt before calling the Gmail API.

        Inserts a CREATING row keyed by operation_id. Returns True if this
        process won the reservation (the row was inserted), False if an
        active reservation (creating/created/uncertain) already exists
        for this gmail_message_id or operation_id.

        This is the persist-before-call step: the attempt is recorded in
        SQLite *before* any Gmail API call is made, so a crash after the
        API call leaves a recoverable CREATING record.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO drafts
                        (draft_id, message_id, user_id, status, created_at, updated_at,
                         mime_message_id, subject, to_address, gmail_draft_id, thread_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (
                        operation_id,
                        gmail_message_id,
                        user_id,
                        STATE_CREATING,
                        now,
                        now,
                        mime_message_id,
                        subject,
                        to_address,
                    ),
                )
                won = cursor.rowcount == 1
            except sqlite3.IntegrityError:
                # Unique constraint conflict (either draft_id or active message_id index)
                return False

            if won:
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO processed_messages
                        (message_id, processed_at, action, draft_id, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (gmail_message_id, now, "reply", operation_id, STATE_CREATING),
                )
                conn.commit()
            return won

    # ------------------------------------------------------------------
    # Confirm / fail / uncertain after the Gmail API call
    # ------------------------------------------------------------------

    def confirm_creation(
        self,
        operation_id: str,
        gmail_draft_id: str,
        thread_id: Optional[str] = None,
        gmail_message_id: Optional[str] = None,
    ) -> None:
        """Mark a creation attempt as confirmed with the real Gmail draft ID.

        Stores the Gmail draft ID, thread ID, and transitions status to
        created. Called only after the Gmail API call has returned
        successfully.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE drafts
                SET status = ?, updated_at = ?, gmail_draft_id = ?, thread_id = ?
                WHERE draft_id = ?
                """,
                (STATE_CREATED, now, gmail_draft_id, thread_id, operation_id),
            )
            if gmail_message_id:
                cursor.execute(
                    """
                    UPDATE processed_messages
                    SET status = ?, processed_at = ?, draft_id = ?
                    WHERE message_id = ?
                    """,
                    (STATE_CREATED, now, gmail_draft_id, gmail_message_id),
                )
            conn.commit()

    def mark_failed(self, operation_id: str) -> None:
        """Mark a creation attempt as failed (Gmail API call failed)."""
        self._set_status_by_operation(operation_id, STATE_FAILED)

    def mark_uncertain(
        self, operation_id: str, gmail_draft_id: Optional[str] = None
    ) -> None:
        """Mark a creation attempt as uncertain.

        Used when the Gmail API call succeeded but SQLite persistence
        failed afterwards, or when API call outcome is ambiguous.
        Never blindly retry an uncertain attempt.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE drafts
                SET status = ?, updated_at = ?,
                    gmail_draft_id = COALESCE(?, gmail_draft_id)
                WHERE draft_id = ?
                """,
                (STATE_UNCERTAIN, now, gmail_draft_id, operation_id),
            )
            conn.commit()

    def _set_status_by_operation(self, operation_id: str, status: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE drafts SET status = ?, updated_at = ? WHERE draft_id = ?
                """,
                (status, now, operation_id),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Backward-compatible status transitions (used by existing code/tests)
    # ------------------------------------------------------------------

    def get_draft_status(self, message_id: str) -> Optional[str]:
        """Return the current draft status for a message, or None if not tracked."""
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT status FROM processed_messages WHERE message_id = ?",
                (message_id,),
            )
            row = cursor.fetchone()
            return row["status"] if row else None

    def is_draft_created(self, message_id: str) -> bool:
        """Return True if a draft has been successfully created for this message."""
        status = self.get_draft_status(message_id)
        return status == STATE_CREATED

    def set_creating(self, message_id: str, draft_id: str) -> None:
        """Transition a draft to the 'creating' state."""
        self._set_status(message_id, draft_id, STATE_CREATING)

    def set_created(self, message_id: str, draft_id: str) -> None:
        """Transition a draft to the 'created' state."""
        self._set_status(message_id, draft_id, STATE_CREATED)

    def set_failed(self, message_id: str, draft_id: str) -> None:
        """Transition a draft to the 'failed' state."""
        self._set_status(message_id, draft_id, STATE_FAILED)

    def _set_status(self, message_id: str, draft_id: str, status: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE drafts
                SET status = ?, updated_at = ?
                WHERE draft_id = ? AND message_id = ?
                """,
                (status, now, draft_id, message_id),
            )
            cursor.execute(
                """
                UPDATE processed_messages
                SET status = ?, processed_at = ?
                WHERE message_id = ?
                """,
                (status, now, message_id),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def get_draft_by_operation(self, operation_id: str) -> Optional[dict]:
        """Return the draft record for an operation_id, or None."""
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM drafts WHERE draft_id = ?", (operation_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_stale_creating(self, older_than_seconds: int = 300) -> list[dict]:
        """Find drafts stuck in CREATING or UNCERTAIN for reconciliation."""
        cutoff = datetime.now(timezone.utc).timestamp() - older_than_seconds
        cutoff_iso = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM drafts WHERE status IN (?, ?) AND updated_at < ?
                """,
                (STATE_CREATING, STATE_UNCERTAIN, cutoff_iso),
            )
            return [dict(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Backward-compatible wrappers around the existing db API
    # ------------------------------------------------------------------

    def is_message_processed(self, message_id: str) -> bool:
        """Check if a message has already been processed."""
        return self.is_draft_created(message_id) or self.get_draft_status(
            message_id
        ) is not None

    def mark_message_processed(
        self,
        message_id: str,
        action: str,
        draft_id: Optional[str] = None,
    ) -> None:
        """Record a processed message (backward-compatible signature)."""
        now = datetime.now(timezone.utc).isoformat()
        if draft_id:
            self.record_draft_attempt(
                message_id=message_id,
                draft_id=draft_id,
                status=STATE_CREATED,
                subject=None,
                to_address=None,
            )
        else:
            with self._connect() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO processed_messages
                        (message_id, processed_at, action, draft_id, status)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (message_id, now, action, draft_id, "processed"),
                )
                conn.commit()

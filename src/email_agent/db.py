import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from email_agent.config import BASE_DIR
from email_agent.models import AuditLogEntry

DEFAULT_DB_PATH = BASE_DIR / "email_agent.db"


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target_path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite tables for idempotency and audit logging."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_messages (
                message_id TEXT PRIMARY KEY,
                processed_at TEXT NOT NULL,
                action TEXT NOT NULL,
                draft_id TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                reasons TEXT NOT NULL,
                model_used TEXT NOT NULL
            )
            """
        )
        conn.commit()


def is_message_processed(message_id: str, db_path: Optional[Path] = None) -> bool:
    """Check if a Gmail message ID has already been processed."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM processed_messages WHERE message_id = ?", (message_id,))
        return cursor.fetchone() is not None


def mark_message_processed(
    message_id: str,
    action: str,
    draft_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Record a processed message to guarantee idempotency."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO processed_messages (message_id, processed_at, action, draft_id)
            VALUES (?, ?, ?, ?)
            """,
            (message_id, now, action, draft_id),
        )
        conn.commit()


def log_audit(entry: AuditLogEntry, db_path: Optional[Path] = None) -> None:
    """Store audit log entry in SQLite."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO audit_logs (message_id, timestamp, action, category, confidence, reasons, model_used)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.message_id,
                entry.timestamp,
                entry.action,
                entry.category,
                entry.confidence,
                entry.reasons,
                entry.model_used,
            ),
        )
        conn.commit()


def get_audit_logs(limit: int = 20, db_path: Optional[Path] = None) -> List[AuditLogEntry]:
    """Retrieve recent audit log entries."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, message_id, timestamp, action, category, confidence, reasons, model_used
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        return [
            AuditLogEntry(
                id=row["id"],
                message_id=row["message_id"],
                timestamp=row["timestamp"],
                action=row["action"],
                category=row["category"],
                confidence=row["confidence"],
                reasons=row["reasons"],
                model_used=row["model_used"],
            )
            for row in rows
        ]

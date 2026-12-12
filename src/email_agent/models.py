from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class ActionEnum(str, Enum):
    REPLY = "reply"
    IGNORE = "ignore"
    FLAG = "flag"


class LLMAnalysisResult(BaseModel):
    """Strict JSON schema returned by LLMClient for classification and summary."""

    action: ActionEnum = Field(
        ...,
        description="The action to take: reply, ignore, or flag",
    )
    category: str = Field(
        ...,
        description="Category of the email (e.g. direct_question, newsletter, financial)",
    )
    summary: str = Field(
        ...,
        description="Short summary of the email content",
    )
    reply_text: Optional[str] = Field(
        default="",
        description="Draft reply text if action is reply; empty otherwise",
    )
    confidence: float = Field(
        ...,
        description="Confidence score between 0.0 and 1.0",
    )
    reasons: List[str] = Field(
        default_factory=list,
        description="Reasons supporting the classification and action decision",
    )


class ParsedEmail(BaseModel):
    """Normalized email metadata and content."""

    message_id: str
    thread_id: str
    subject: str
    sender: str  # Full sender header (e.g. "John Doe <john@example.com>")
    sender_email: str  # Extracted email address (e.g. "john@example.com")
    recipient: str
    reply_to: Optional[str] = None
    date: str
    body_plain: str
    body_html: Optional[str] = None
    is_auto_reply: bool = False
    has_attachments: bool = False
    in_reply_to: Optional[str] = None
    references: Optional[str] = None


class AuditLogEntry(BaseModel):
    """Schema for audit log record."""

    id: Optional[int] = None
    message_id: str
    timestamp: str
    action: str
    category: str
    confidence: float
    reasons: str
    model_used: str

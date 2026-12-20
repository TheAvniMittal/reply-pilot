"""SQLAlchemy ORM models for ReplyPilot.

Tables:
1. inbound_replies   - every incoming email, its classification, extracted JSON, and current status
2. reply_drafts      - AI-generated drafts, human edits, approval metadata, and send status
3. status_history    - append-only audit log of every status transition
4. suppression_list  - emails that must NEVER receive automated or manual sends while active
5. kb_entries        - knowledge-base snippets (only active + approved entries enter LLM prompts)
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Shared declarative base for all ReplyPilot tables."""


class InboundReply(Base):
    """Stores each standalone inbound email and its processing state."""

    __tablename__ = "inbound_replies"
    __table_args__ = (
        CheckConstraint(
            "source IN ('outreach_reply', 'inbound_enquiry')",
            name="ck_inbound_replies_source",
        ),
        CheckConstraint(
            "decided_by IS NULL OR decided_by IN ('rule', 'llm', 'human')",
            name="ck_inbound_replies_decided_by",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Sender address always comes from the request or email header, never from the LLM
    sender_email: Mapped[str] = mapped_column(String(320), nullable=False, index=True)
    reply_to: Mapped[str | None] = mapped_column(String(320), nullable=True)
    subject: Mapped[str | None] = mapped_column(String(500), nullable=True)
    raw_body: Mapped[str] = mapped_column(Text, nullable=False)

    # RFC 5322 Message-ID (unique when present) prevents duplicate ingestion of the same email
    message_id: Mapped[str | None] = mapped_column(String(500), unique=True, nullable=True)
    in_reply_to: Mapped[str | None] = mapped_column(String(500), nullable=True)

    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="outreach_reply"
    )
    classification: Mapped[str | None] = mapped_column(String(32), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    extracted_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Email address detected in body text via regex + validation (stored separately from sender_email)
    contact_email_in_body: Mapped[str | None] = mapped_column(String(320), nullable=True)
    off_topic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    follow_up_after: Mapped[date | None] = mapped_column(Date, nullable=True)

    current_status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="RECEIVED", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    # Relationships
    drafts: Mapped[list["ReplyDraft"]] = relationship(
        back_populates="reply", cascade="all, delete-orphan"
    )
    status_history: Mapped[list["StatusHistory"]] = relationship(
        back_populates="reply", cascade="all, delete-orphan"
    )


class ReplyDraft(Base):
    """Stores LLM-generated reply drafts, human edits, approval, and send results."""

    __tablename__ = "reply_drafts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reply_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("inbound_replies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    draft_body: Mapped[str] = mapped_column(Text, nullable=False)
    edited_body: Mapped[str | None] = mapped_column(Text, nullable=True)

    # IDs of kb_entries grounded in the draft, plus any prospect questions the KB couldn't answer
    source_kb_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False, default=list)
    unanswered_questions: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)

    # Human-in-the-loop approval & delivery tracking
    approved_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    send_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    reply: Mapped["InboundReply"] = relationship(back_populates="drafts")


class StatusHistory(Base):
    """Append-only audit trail recording every status transition for an inbound reply."""

    __tablename__ = "status_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reply_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("inbound_replies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    from_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    to_status: Mapped[str] = mapped_column(String(64), nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    reply: Mapped["InboundReply"] = relationship(back_populates="status_history")


class SuppressionEntry(Base):
    """Tracks suppressed email addresses (unsubscribe / not interested)."""

    __tablename__ = "suppression_list"
    __table_args__ = (
        CheckConstraint(
            "type IN ('do_not_contact', 'not_interested')",
            name="ck_suppression_list_type",
        ),
        CheckConstraint(
            "source IN ('rule', 'llm', 'human')",
            name="ck_suppression_list_source",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class KBEntry(Base):
    """Knowledge-base snippets imported from company docs and reviewed by a human."""

    __tablename__ = "kb_entries"
    __table_args__ = (
        CheckConstraint(
            "review_status IN ('pending_review', 'approved', 'rejected')",
            name="ck_kb_entries_review_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source: Mapped[str | None] = mapped_column(String(255), nullable=True)
    section_anchor: Mapped[str | None] = mapped_column(String(255), nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending_review"
    )
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

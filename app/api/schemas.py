"""Pydantic request and response schemas for the ReplyPilot FastAPI backend."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

from app.schemas import Label


# ---------------------------------------------------------------------------
# Request Schemas (strict input validation)
# ---------------------------------------------------------------------------


class IngestReplyRequest(BaseModel):
    """Payload for POST /replies/ingest."""

    model_config = ConfigDict(extra="forbid")

    sender_email: EmailStr
    reply_to: EmailStr | None = None
    subject: str | None = None
    raw_body: str = Field(..., min_length=1)
    headers: dict[str, str] = Field(default_factory=dict)
    message_id: str | None = None
    in_reply_to: str | None = None
    source: Literal["outreach_reply", "inbound_enquiry"] = "outreach_reply"


class ReviewActionRequest(BaseModel):
    """Payload for POST /replies/{id}/review."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit_and_approve", "reject"]
    approved_by: str | None = None
    edited_body: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def validate_action_fields(self) -> "ReviewActionRequest":
        if self.action in {"approve", "edit_and_approve"}:
            if not self.approved_by or not self.approved_by.strip():
                raise ValueError("'approved_by' is required for approve / edit_and_approve.")
        if self.action == "edit_and_approve":
            if not self.edited_body or not self.edited_body.strip():
                raise ValueError("'edited_body' is required for edit_and_approve.")
        return self


class TriageActionRequest(BaseModel):
    """Payload for POST /replies/{id}/triage."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["suppress", "snooze", "manual_email", "reclassify"]
    reason: str | None = None
    suppression_type: Literal["do_not_contact", "not_interested"] = "not_interested"
    follow_up_after: date | None = None
    body: str | None = None
    approved_by: str | None = None
    new_label: Label | None = None
    off_topic: bool = False
    note: str | None = None

    @model_validator(mode="after")
    def validate_action_fields(self) -> "TriageActionRequest":
        if self.action == "snooze" and self.follow_up_after is None:
            raise ValueError("'follow_up_after' (YYYY-MM-DD) is required for snooze.")
        if self.action == "manual_email":
            if not self.body or not self.body.strip():
                raise ValueError("'body' is required for manual_email.")
            if not self.approved_by or not self.approved_by.strip():
                raise ValueError("'approved_by' is required for manual_email.")
        if self.action == "reclassify" and self.new_label is None:
            raise ValueError("'new_label' is required for reclassify.")
        return self


class KBEntryCreateRequest(BaseModel):
    """Payload for POST /kb."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    category: str | None = Field(default="manual", max_length=100)
    source: str = Field(default="manual", max_length=255)
    section_anchor: str | None = Field(default=None, max_length=255)


class KBEntryUpdateRequest(BaseModel):
    """Payload for PUT /kb/{id}."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, min_length=1)
    category: str | None = Field(default=None, max_length=100)
    active: bool | None = None


class KBImportRequest(BaseModel):
    """Payload for POST /kb/import (optional source override; defaults to KB_SOURCE)."""

    model_config = ConfigDict(extra="forbid")

    source: str | None = None


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------


class StatusHistoryItem(BaseModel):
    id: int
    from_status: str | None
    to_status: str
    note: str | None
    timestamp: datetime


class SourceTagItem(BaseModel):
    id: int
    title: str
    category: str | None
    section_anchor: str | None


class DraftResponse(BaseModel):
    id: int
    reply_id: int
    draft_body: str
    edited_body: str | None
    source_kb_ids: list[int]
    unanswered_questions: list[str]
    approved_by: str | None
    approved_at: datetime | None
    sent_at: datetime | None
    send_error: str | None
    guardrail_warnings: list[str] = Field(default_factory=list)


class ReplySummaryResponse(BaseModel):
    id: int
    sender_email: str
    reply_to: str | None
    subject: str | None
    source: str
    classification: str | None
    decided_by: str | None
    off_topic: bool
    follow_up_after: date | None
    current_status: str
    created_at: datetime


class ReplyDetailResponse(BaseModel):
    id: int
    sender_email: str
    reply_to: str | None
    subject: str | None
    raw_body: str
    message_id: str | None
    in_reply_to: str | None
    source: str
    classification: str | None
    decided_by: str | None
    extracted_json: dict[str, Any] | None
    body_emails: list[str]
    contact_email_in_body: str | None
    email_mismatch: bool
    off_topic: bool
    follow_up_after: date | None
    current_status: str
    created_at: datetime
    draft: DraftResponse | None
    source_tags: list[SourceTagItem]
    status_history: list[StatusHistoryItem]
    paused: bool
    interrupt_type: str | None
    interrupt_payload: dict[str, Any] | None


class SuppressionEntryResponse(BaseModel):
    id: int
    email: str
    type: str
    reason: str | None
    source: str
    active: bool
    created_at: datetime


class KBEntryResponse(BaseModel):
    id: int
    title: str
    content: str
    category: str | None
    source: str | None
    section_anchor: str | None
    content_hash: str | None
    imported_at: datetime
    review_status: str
    active: bool
    updated_at: datetime


class KBImportResponse(BaseModel):
    source: str
    added: list[int]
    updated: list[int]
    pending_revisions_for_approved: list[int]
    skipped: list[int]
    flagged_missing: list[int]


class MailFetchResponse(BaseModel):
    new: int
    skipped: int
    ignored: int
    ingested_reply_ids: list[int]
    errors: list[str]

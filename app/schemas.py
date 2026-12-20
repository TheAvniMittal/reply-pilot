"""Pydantic schemas for classification, structured extraction, drafting, and inbound mail.

Why Pydantic here?
- Enforces the exact 5 allowed classification labels (Label enum).
- Validates LLM JSON outputs strictly (extra fields rejected) before routing or saving to DB.
- Validates email addresses via EmailStr so malformed addresses are rejected immediately.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class Label(str, Enum):
    """The exact 5 inbound-email classifications supported by ReplyPilot."""

    INTERESTED = "Interested"
    NEEDS_MORE_INFO = "Needs More Info"
    NOT_INTERESTED = "Not Interested"
    OUT_OF_OFFICE = "Out of Office"
    UNSUBSCRIBE = "Unsubscribe"


class InboundEmailInput(BaseModel):
    """Validated inbound email payload coming from the API, UI, or Gmail IMAP.

    The sender_email always originates from the mail header / request, never from the LLM.
    """

    model_config = ConfigDict(extra="forbid")

    sender_email: EmailStr
    reply_to: EmailStr | None = None
    subject: str | None = None
    raw_body: str = Field(..., min_length=1)
    message_id: str | None = None
    in_reply_to: str | None = None
    source: Literal["outreach_reply", "inbound_enquiry"] = "outreach_reply"


class ExtractionResult(BaseModel):
    """Validated Stage 2 LLM classification + structured extraction output."""

    model_config = ConfigDict(extra="forbid")

    label: Label
    name: str | None = None
    company: str | None = None
    intent: str = Field(..., min_length=1, description="Short summary of what the sender wants.")
    meeting_time_requested: str | None = None
    questions_asked: list[str] = Field(default_factory=list)
    follow_up_after: date | None = Field(
        default=None,
        description="ISO date (YYYY-MM-DD) when the sender asked to be contacted later.",
    )
    follow_up_phrase: str | None = Field(
        default=None,
        description="Original wording in the email mentioning a future follow-up time.",
    )
    off_topic: bool = False
    contact_email_in_body: EmailStr | None = Field(
        default=None,
        description="Email address found in the body (validated separately from sender_email).",
    )


class DraftResult(BaseModel):
    """Validated LLM reply draft output (only generated for Interested / Needs More Info)."""

    model_config = ConfigDict(extra="forbid")

    draft_body: str = Field(..., min_length=1)
    unanswered_questions: list[str] = Field(default_factory=list)
    source_kb_ids: list[int] = Field(default_factory=list)

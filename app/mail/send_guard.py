"""Single canonical send guard used by EVERY send path in ReplyPilot.

Before ANY email is sent (simulated OR SMTP, drafted OR manual), check_send_guard()
enforces ALL three hard invariants:
1. A recorded approval event exists in status_history (to_status == 'APPROVED')
   AND the draft has approved_by + approved_at recorded.
2. Neither the recipient address nor the original sender_email is on the active
   suppression_list.
3. If DEMO_MODE=true, the recipient address MUST be listed in ALLOWED_RECIPIENTS.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.models import InboundReply, ReplyDraft, StatusHistory, SuppressionEntry


@dataclass(frozen=True)
class SendGuardResult:
    """Outcome of the pre-send safety check."""

    allowed: bool
    recipient: str
    blocked_status: str | None = None
    reason: str | None = None


def _is_suppressed(session: Session, email: str) -> bool:
    normalized = email.strip().lower()
    if not normalized:
        return False
    row = session.execute(
        select(SuppressionEntry).where(
            SuppressionEntry.email == normalized,
            SuppressionEntry.active.is_(True),
        )
    ).scalar_one_or_none()
    return row is not None


def _has_approval_in_status_history(session: Session, reply_id: int) -> bool:
    row = session.execute(
        select(StatusHistory.id)
        .where(
            StatusHistory.reply_id == reply_id,
            StatusHistory.to_status == "APPROVED",
        )
        .limit(1)
    ).scalar_one_or_none()
    return row is not None


def check_send_guard(
    session: Session,
    reply: InboundReply,
    draft: ReplyDraft,
    settings: Settings | None = None,
) -> SendGuardResult:
    """Validate all hard safety rules before allowing any send."""
    active_settings = settings or get_settings()
    # Always address replies to the original mail-header sender (never a body-extracted address)
    recipient = reply.sender_email.strip().lower()

    # 1. Recorded human approval MUST exist in status_history AND on the draft
    if (
        not _has_approval_in_status_history(session, reply.id)
        or not draft.approved_by
        or draft.approved_at is None
    ):
        return SendGuardResult(
            allowed=False,
            recipient=recipient,
            blocked_status="SEND_BLOCKED_NO_APPROVAL",
            reason="Blocked: no recorded human APPROVED event in status_history / draft.",
        )

    # 2. Original sender (and reply_to header if present) MUST NOT be on the active suppression list
    if _is_suppressed(session, recipient) or (
        reply.reply_to and _is_suppressed(session, reply.reply_to)
    ):
        return SendGuardResult(
            allowed=False,
            recipient=recipient,
            blocked_status="SEND_BLOCKED_SUPPRESSED",
            reason=f"Blocked: {recipient} is on the active suppression list.",
        )

    # 3. When DEMO_MODE=true, recipient MUST be in ALLOWED_RECIPIENTS
    if active_settings.demo_mode:
        allowed_set = set(active_settings.allowed_recipients_list)
        if recipient not in allowed_set:
            return SendGuardResult(
                allowed=False,
                recipient=recipient,
                blocked_status="SEND_BLOCKED_DEMO_ALLOWLIST",
                reason=(
                    f"Blocked: DEMO_MODE=true and '{recipient}' is not in ALLOWED_RECIPIENTS."
                ),
            )

    return SendGuardResult(allowed=True, recipient=recipient)

"""Outbound email sender (simulated default + Gmail SMTP over SSL) for ReplyPilot.

Design guarantees:
- Calls the single canonical check_send_guard() BEFORE every send (simulated OR smtp).
- Refusals are recorded in status_history and draft.send_error; SMTP is never opened.
- In SEND_MODE=simulated (default): sends NO real email, marks SENT with full audit history.
- In SEND_MODE=smtp: connects via smtplib.SMTP_SSL('smtp.gmail.com', 465) using
  GMAIL_ADDRESS and GMAIL_APP_PASSWORD from .env.
- Replies set Subject='Re: <original subject>', In-Reply-To and References to the original
  Message-ID, From=GMAIL_ADDRESS, and To=original sender_email (never a body-extracted email).
- Records SENT with timestamp on success, or SEND_FAILED with sanitized error on failure.
- Never logs passwords or full email bodies at INFO level.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
import logging
import smtplib
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.models import InboundReply, ReplyDraft, StatusHistory
from app.mail.send_guard import check_send_guard


logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465
SMTP_TIMEOUT_SECONDS = 20


@dataclass(frozen=True)
class SendOutcome:
    """Result returned after attempting to send an approved reply."""

    status: str
    sent: bool
    mode: str
    recipient: str
    error: str | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _format_reply_subject(original_subject: str | None) -> str:
    """Prefix 'Re: ' cleanly without doubling an existing 'Re:' prefix."""
    subj = (original_subject or "").strip()
    if not subj:
        return "Re: Your message"
    if subj.lower().startswith("re:"):
        return subj
    return f"Re: {subj}"


def _sanitize_error(exc: Exception, secret: str) -> str:
    """Ensure credentials can never appear inside stored error messages or logs."""
    text = f"{exc.__class__.__name__}: {exc}"
    if secret and secret in text:
        text = text.replace(secret, "***")
    return text


def build_reply_email_message(
    reply: InboundReply,
    draft: ReplyDraft,
    from_address: str,
) -> EmailMessage:
    """Construct the RFC 5322 reply EmailMessage with Gmail threading headers."""
    msg = EmailMessage()
    msg["From"] = from_address.strip()
    # Always send to the original mail-header sender, never a body-extracted address
    msg["To"] = reply.sender_email.strip().lower()
    msg["Subject"] = _format_reply_subject(reply.subject)

    if reply.message_id:
        msg_id = reply.message_id.strip()
        msg["In-Reply-To"] = msg_id
        if reply.in_reply_to:
            msg["References"] = f"{reply.in_reply_to.strip()} {msg_id}"
        else:
            msg["References"] = msg_id

    body_text = (draft.edited_body or draft.draft_body).strip()
    msg.set_content(body_text)
    return msg


def _record_transition(
    session: Session,
    reply: InboundReply,
    to_status: str,
    note: str,
) -> None:
    from_status = reply.current_status
    reply.current_status = to_status
    session.add(
        StatusHistory(
            reply_id=reply.id,
            from_status=from_status,
            to_status=to_status,
            note=note,
        )
    )


def send_approved_reply(
    session: Session,
    reply: InboundReply,
    draft: ReplyDraft,
    settings: Settings | None = None,
    smtp_factory: Callable[..., Any] = smtplib.SMTP_SSL,
) -> SendOutcome:
    """Enforce the shared send guard, then send via simulated mode or Gmail SMTP."""
    active_settings = settings or get_settings()

    # 1. Shared send guard (approval in status_history, suppression, DEMO_MODE allowlist)
    guard = check_send_guard(session, reply, draft, settings=active_settings)
    if not guard.allowed:
        assert guard.blocked_status is not None
        draft.send_error = guard.reason
        _record_transition(session, reply, guard.blocked_status, guard.reason or "Send blocked")
        session.commit()
        logger.info(
            "Send blocked for reply_id=%s draft_id=%s status=%s",
            reply.id,
            draft.id,
            guard.blocked_status,
        )
        return SendOutcome(
            status=guard.blocked_status,
            sent=False,
            mode=active_settings.send_mode,
            recipient=guard.recipient,
            error=guard.reason,
        )

    # 2. Simulated mode (default): mark SENT with full audit history, NO network / SMTP call
    if active_settings.send_mode == "simulated":
        draft.sent_at = _utcnow()
        draft.send_error = None
        _record_transition(
            session,
            reply,
            "SENT",
            (
                f"Simulated send to {guard.recipient} "
                f"(draft_id={draft.id}, approved_by={draft.approved_by}, SEND_MODE=simulated)"
            ),
        )
        session.commit()
        logger.info(
            "Simulated send recorded for reply_id=%s draft_id=%s to=%s",
            reply.id,
            draft.id,
            guard.recipient,
        )
        return SendOutcome(
            status="SENT",
            sent=True,
            mode="simulated",
            recipient=guard.recipient,
        )

    # 3. Live Gmail SMTP mode (SEND_MODE=smtp)
    gmail_address = active_settings.gmail_address.strip()
    gmail_password = active_settings.gmail_app_password.strip()
    if not gmail_address or not gmail_password:
        err_msg = (
            "Missing GMAIL_ADDRESS or GMAIL_APP_PASSWORD in .env for SEND_MODE=smtp. "
            "Run 'python scripts/setup_env.py' in your terminal."
        )
        draft.send_error = err_msg
        _record_transition(session, reply, "SEND_FAILED", err_msg)
        session.commit()
        return SendOutcome(
            status="SEND_FAILED",
            sent=False,
            mode="smtp",
            recipient=guard.recipient,
            error=err_msg,
        )

    msg = build_reply_email_message(reply, draft, from_address=gmail_address)

    try:
        with smtp_factory(SMTP_HOST, SMTP_PORT, timeout=SMTP_TIMEOUT_SECONDS) as smtp:
            smtp.login(gmail_address, gmail_password)
            smtp.send_message(msg)
    except (smtplib.SMTPException, OSError) as exc:
        err_msg = _sanitize_error(exc, gmail_password)
        draft.send_error = err_msg
        _record_transition(session, reply, "SEND_FAILED", f"SMTP send failed: {err_msg}")
        session.commit()
        logger.warning("SMTP send failed for reply_id=%s draft_id=%s: %s", reply.id, draft.id, err_msg)
        return SendOutcome(
            status="SEND_FAILED",
            sent=False,
            mode="smtp",
            recipient=guard.recipient,
            error=err_msg,
        )

    draft.sent_at = _utcnow()
    draft.send_error = None
    _record_transition(
        session,
        reply,
        "SENT",
        (
            f"Sent via Gmail SMTP to {guard.recipient} "
            f"(draft_id={draft.id}, approved_by={draft.approved_by}, "
            f"in_reply_to={reply.message_id or 'none'})"
        ),
    )
    session.commit()
    logger.info(
        "SMTP send succeeded for reply_id=%s draft_id=%s to=%s",
        reply.id,
        draft.id,
        guard.recipient,
    )
    return SendOutcome(
        status="SENT",
        sent=True,
        mode="smtp",
        recipient=guard.recipient,
    )

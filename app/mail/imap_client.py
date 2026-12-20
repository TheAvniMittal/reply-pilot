"""Gmail IMAP inbound email fetcher (app/mail/imap_client.py).

Design guarantees:
- Connects over SSL to imap.gmail.com (port 993) using GMAIL_ADDRESS and GMAIL_APP_PASSWORD from .env.
- Never hardcodes or logs credentials or full email bodies at INFO level.
- Fetches UNSEEN messages from INBOX using BODY.PEEK[] so Gmail does NOT prematurely mark them seen.
- Marks a message as \\Seen ONLY AFTER it has been saved to inbound_replies.
- Skips duplicate Message-IDs already stored in inbound_replies.
- Enforces optional INGEST_ALLOWED_SENDERS allowlist (logs & ignores unlisted senders).
- Extracts Auto-Submitted / X-Autoreply headers and passes them to Stage 1 rule triage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from email import message_from_bytes, policy
from email.message import Message
from email.utils import parseaddr
import imaplib
import logging
from typing import Any, Callable

from bs4 import BeautifulSoup
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.graph import create_inbound_reply, start_workflow
from app.config import Settings, get_settings
from app.db.models import InboundReply


logger = logging.getLogger(__name__)

IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993


class IMAPFetchError(RuntimeError):
    """Raised on IMAP connection, authentication, or protocol errors."""


@dataclass(frozen=True)
class ParsedInboundEmail:
    """Structured fields parsed from a raw RFC 5322 email."""

    sender_email: str
    reply_to: str | None
    subject: str | None
    message_id: str | None
    in_reply_to: str | None
    raw_body: str
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class MailFetchResult:
    """Summary counts returned by POST /mail/fetch."""

    new: int = 0
    skipped: int = 0
    ignored: int = 0
    ingested_reply_ids: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _html_to_text(html_content: str) -> str:
    """Convert an HTML-only email body into readable plain text (preserving inline words)."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()
    # Add line breaks around block elements without splitting inline tags like <b> or <a>
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]):
        block.append("\n")
    lines = [" ".join(line.split()) for line in soup.get_text().splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _extract_body(msg: Message) -> str:
    """Extract email body preferring text/plain and falling back to HTML -> text."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disposition = str(part.get_content_disposition() or "").lower()
            if disposition == "attachment":
                continue

            content_type = part.get_content_type().lower()
            try:
                payload = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True) or b""
                charset = part.get_content_charset() or "utf-8"
                payload = raw.decode(charset, errors="replace")

            text = str(payload).strip()
            if not text:
                continue
            if content_type == "text/plain":
                plain_parts.append(text)
            elif content_type == "text/html":
                html_parts.append(text)
    else:
        content_type = msg.get_content_type().lower()
        try:
            payload = msg.get_content()
        except Exception:
            raw = msg.get_payload(decode=True) or b""
            charset = msg.get_content_charset() or "utf-8"
            payload = raw.decode(charset, errors="replace")

        text = str(payload).strip()
        if content_type == "text/html":
            html_parts.append(text)
        elif text:
            plain_parts.append(text)

    if plain_parts:
        return "\n\n".join(plain_parts).strip()
    if html_parts:
        return _html_to_text("\n\n".join(html_parts))
    return ""


def parse_raw_email(raw_bytes: bytes) -> ParsedInboundEmail:
    """Parse raw RFC 5322 email bytes into structured fields and auto-reply headers."""
    msg = message_from_bytes(raw_bytes, policy=policy.default)

    _, from_addr = parseaddr(str(msg.get("From") or ""))
    sender_email = from_addr.strip().lower()

    _, reply_to_addr = parseaddr(str(msg.get("Reply-To") or ""))
    reply_to = reply_to_addr.strip().lower() or None

    subject_raw = msg.get("Subject")
    subject = str(subject_raw).strip() if subject_raw is not None else None

    msg_id_raw = msg.get("Message-ID") or msg.get("Message-Id")
    message_id = str(msg_id_raw).strip() if msg_id_raw else None

    in_reply_to_raw = msg.get("In-Reply-To")
    in_reply_to = str(in_reply_to_raw).strip() if in_reply_to_raw else None

    # Capture auto-reply headers to forward to Stage 1 rule triage
    headers: dict[str, str] = {}
    for hdr in ("Auto-Submitted", "X-Autoreply", "Precedence"):
        val = msg.get(hdr)
        if val is not None and str(val).strip():
            headers[hdr] = str(val).strip()

    body = _extract_body(msg)

    return ParsedInboundEmail(
        sender_email=sender_email,
        reply_to=reply_to,
        subject=subject,
        message_id=message_id,
        in_reply_to=in_reply_to,
        raw_body=body,
        headers=headers,
    )


def _extract_raw_bytes_from_fetch(fetch_data: Any) -> bytes | None:
    """Pull the raw RFC 5322 bytes out of an imaplib FETCH response list."""
    if not fetch_data:
        return None
    for item in fetch_data:
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], (bytes, bytearray)):
            return bytes(item[1])
    return None


def fetch_and_ingest_unseen(
    session_factory: sessionmaker[Session],
    graph: Any,
    settings: Settings | None = None,
    imap_factory: Callable[[str, int], Any] = imaplib.IMAP4_SSL,
) -> MailFetchResult:
    """Fetch UNSEEN Gmail messages from INBOX, save them, run LangGraph, and mark \\Seen after save."""
    active_settings = settings or get_settings()
    gmail_address = active_settings.gmail_address.strip()
    gmail_password = active_settings.gmail_app_password.strip()

    if not gmail_address:
        raise IMAPFetchError(
            "GMAIL_ADDRESS is not set in .env. Run 'python scripts/setup_env.py' in your terminal."
        )
    if not gmail_password:
        raise IMAPFetchError(
            "GMAIL_APP_PASSWORD is not set in .env. Run 'python scripts/setup_env.py' in your terminal "
            "to enter your 16-character Gmail App Password."
        )

    allowed_senders = set(active_settings.ingest_allowed_senders_list)
    result = MailFetchResult()

    conn: Any = None
    try:
        conn = imap_factory(IMAP_HOST, IMAP_PORT)
        conn.login(gmail_address, gmail_password)
        status_sel, _ = conn.select("INBOX")
        if status_sel != "OK":
            raise IMAPFetchError("Failed to select Gmail INBOX.")

        status_search, search_data = conn.uid("search", None, "UNSEEN")
        if status_search != "OK":
            raise IMAPFetchError("Failed to search UNSEEN messages in Gmail INBOX.")

        raw_uids = search_data[0] if search_data and search_data[0] else b""
        uids = raw_uids.decode("ascii", errors="ignore").split() if isinstance(raw_uids, bytes) else str(raw_uids).split()

        logger.info("IMAP poll found %d UNSEEN message(s) in INBOX.", len(uids))

        for uid in uids:
            # Use BODY.PEEK[] so fetching does NOT automatically mark the email \Seen
            status_fetch, fetch_data = conn.uid("fetch", uid, "(BODY.PEEK[])")
            if status_fetch != "OK":
                result.errors.append(f"UID {uid}: IMAP fetch failed.")
                continue

            raw_bytes = _extract_raw_bytes_from_fetch(fetch_data)
            if not raw_bytes:
                result.errors.append(f"UID {uid}: empty message payload.")
                continue

            parsed = parse_raw_email(raw_bytes)
            if not parsed.sender_email:
                result.ignored += 1
                logger.info("Ignoring UID %s: missing sender email address.", uid)
                continue

            # Ignore our own demo Gmail address to prevent self-ingestion loops
            if parsed.sender_email == gmail_address.lower():
                result.ignored += 1
                logger.info("Ignoring UID %s: self-sent message from %s.", uid, parsed.sender_email)
                continue

            # Enforce optional INGEST_ALLOWED_SENDERS allowlist (log sender only, never body)
            if allowed_senders and parsed.sender_email not in allowed_senders:
                result.ignored += 1
                logger.info(
                    "Ignoring UID %s from '%s' (not in INGEST_ALLOWED_SENDERS).",
                    uid,
                    parsed.sender_email,
                )
                continue

            # Check duplicate Message-ID and save to inbound_replies
            try:
                with session_factory() as session:
                    if parsed.message_id:
                        existing = session.execute(
                            select(InboundReply.id).where(
                                InboundReply.message_id == parsed.message_id
                            )
                        ).scalar_one_or_none()
                        if existing is not None:
                            result.skipped += 1
                            logger.info(
                                "Skipping UID %s: duplicate Message-ID already stored as reply id=%s.",
                                uid,
                                existing,
                            )
                            continue

                    source_type = "outreach_reply" if parsed.in_reply_to else "inbound_enquiry"
                    reply = create_inbound_reply(
                        session=session,
                        sender_email=parsed.sender_email,
                        reply_to=parsed.reply_to,
                        subject=parsed.subject,
                        raw_body=parsed.raw_body or "(empty body)",
                        message_id=parsed.message_id,
                        in_reply_to=parsed.in_reply_to,
                        source=source_type,  # type: ignore[arg-type]
                    )
                    reply_id = reply.id
            except Exception as exc:
                # Do NOT mark \Seen if saving failed!
                result.errors.append(f"UID {uid}: failed to save to database ({exc.__class__.__name__}).")
                logger.warning("Failed to save UID %s; leaving message UNSEEN.", uid)
                continue

            # Mark \Seen ONLY AFTER the inbound reply is safely committed in the database
            conn.uid("store", uid, "+FLAGS", r"(\Seen)")

            # Run the LangGraph pipeline (passing Auto-Submitted / X-Autoreply headers to Stage 1)
            try:
                start_workflow(graph, reply_id, headers=parsed.headers or None)
            except Exception as exc:
                result.errors.append(
                    f"Reply id={reply_id}: saved & marked seen, but workflow error ({exc.__class__.__name__})."
                )
                logger.warning("Workflow failed for saved reply id=%s: %s", reply_id, exc.__class__.__name__)

            result.new += 1
            result.ingested_reply_ids.append(reply_id)
            logger.info(
                "Ingested UID %s as reply id=%s (sender=%s).",
                uid,
                reply_id,
                parsed.sender_email,
            )

        return result
    except imaplib.IMAP4.error as exc:
        raise IMAPFetchError(
            "Gmail IMAP authentication or protocol error. Verify GMAIL_ADDRESS, GMAIL_APP_PASSWORD, "
            "and that IMAP access is enabled in Gmail settings."
        ) from exc
    except OSError as exc:
        raise IMAPFetchError(f"Network error connecting to {IMAP_HOST}:{IMAP_PORT}: {exc}") from exc
    finally:
        if conn is not None:
            try:
                conn.logout()
            except Exception:
                pass

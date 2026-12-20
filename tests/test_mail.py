"""Unit tests for Gmail IMAP inbound & SMTP outbound integration (mocked, zero real network)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from email.message import EmailMessage
from pathlib import Path
import smtplib
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.graph import (
    build_graph,
    create_inbound_reply,
    managed_checkpointer,
    record_status_transition,
    upsert_suppression,
)
from app.api.main import create_app
from app.config import Settings
from app.db.models import Base, InboundReply, ReplyDraft, StatusHistory
from app.mail.imap_client import fetch_and_ingest_unseen, parse_raw_email
from app.mail.smtp_client import send_approved_reply


FIXED_TODAY = date(2026, 12, 18)


def make_test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def build_raw_email(
    *,
    sender: str,
    subject: str,
    plain_body: str | None = None,
    html_body: str | None = None,
    reply_to: str | None = None,
    message_id: str | None = None,
    in_reply_to: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = "demo@example.com"
    msg["Subject"] = subject
    if reply_to:
        msg["Reply-To"] = reply_to
    if message_id:
        msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    for k, v in (extra_headers or {}).items():
        msg[k] = v

    if plain_body is not None and html_body is not None:
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")
    elif html_body is not None:
        msg.set_content(html_body, subtype="html")
    else:
        msg.set_content(plain_body or "")
    return msg.as_bytes()


class FakeIMAP:
    """In-memory mock of imaplib.IMAP4_SSL recording every command in order."""

    def __init__(self, messages_by_uid: dict[str, bytes]) -> None:
        self.messages = messages_by_uid
        self.logged_in = False
        self.marked_seen: list[str] = []
        self.fetch_queries: list[str] = []
        self.events: list[str] = []

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        self.logged_in = True
        self.events.append("login")
        return ("OK", [b"Logged in"])

    def select(self, mailbox: str) -> tuple[str, list[bytes]]:
        self.events.append(f"select:{mailbox}")
        return ("OK", [str(len(self.messages)).encode()])

    def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
        cmd = command.lower()
        if cmd == "search":
            return ("OK", [" ".join(self.messages.keys()).encode()])
        if cmd == "fetch":
            uid_str, query = str(args[0]), str(args[1])
            self.fetch_queries.append(query)
            self.events.append(f"fetch:{uid_str}:{query}")
            return ("OK", [(b"1 (BODY[] {100})", self.messages[uid_str])])
        if cmd == "store":
            uid_str = str(args[0])
            self.marked_seen.append(uid_str)
            self.events.append(f"seen:{uid_str}")
            return ("OK", [b"Stored"])
        raise AssertionError(f"Unexpected IMAP uid command: {command}")

    def logout(self) -> tuple[str, list[bytes]]:
        self.events.append("logout")
        return ("BYE", [b"Logged out"])


class FakeSMTP:
    """In-memory mock of smtplib.SMTP_SSL recording sent EmailMessage objects."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.sent_messages: list[EmailMessage] = []
        self.logged_in_user: str | None = None

    def __enter__(self) -> "FakeSMTP":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def login(self, user: str, password: str) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.logged_in_user = user

    def send_message(self, msg: EmailMessage) -> None:
        self.sent_messages.append(msg)


# ---------------------------------------------------------------------------
# 1. Raw email parsing (multipart text/plain preference + HTML-only fallback)
# ---------------------------------------------------------------------------


def test_parse_raw_email_multipart_and_html_only() -> None:
    raw_multi = build_raw_email(
        sender="Priya Menon <Priya.Menon@Northstar.Example.com>",
        reply_to="reply-priya@northstar.example.com",
        subject="Re: AI Services",
        message_id="<msg-101@northstar.example.com>",
        in_reply_to="<orig-001@demo.example.com>",
        plain_body="Hi AI Services, we are interested in a call.",
        html_body="<p>HTML version should be ignored when text/plain exists</p>",
        extra_headers={"Auto-Submitted": "auto-replied", "X-Autoreply": "yes"},
    )
    parsed = parse_raw_email(raw_multi)
    assert parsed.sender_email == "priya.menon@northstar.example.com"
    assert parsed.reply_to == "reply-priya@northstar.example.com"
    assert parsed.subject == "Re: AI Services"
    assert parsed.message_id == "<msg-101@northstar.example.com>"
    assert parsed.in_reply_to == "<orig-001@demo.example.com>"
    assert parsed.raw_body == "Hi AI Services, we are interested in a call."
    assert parsed.headers["Auto-Submitted"] == "auto-replied"
    assert parsed.headers["X-Autoreply"] == "yes"

    # HTML-only email falls back cleanly to plain text with script/style stripped
    raw_html_only = build_raw_email(
        sender="html@example.com",
        subject="Enquiry",
        html_body="<html><style>p{color:red}</style><script>alert(1)</script><p>Hello <b>AI Services</b>!</p></html>",
    )
    parsed_html = parse_raw_email(raw_html_only)
    assert "Hello AI Services!" in parsed_html.raw_body
    assert "alert(1)" not in parsed_html.raw_body


# ---------------------------------------------------------------------------
# 2. IMAP fetch: duplicate Message-ID, mark-seen ONLY after save, allowlist, auto-reply header
# ---------------------------------------------------------------------------


def test_imap_duplicate_skipped_allowlist_ignored_and_auto_reply_routed_to_rule() -> None:
    SessionLocal = make_test_db()
    settings = Settings(
        gmail_address="demo@example.com",
        gmail_app_password="secret-app-password",
        ingest_allowed_senders="allowed@example.com,ooo@example.com",
        demo_mode=False,
    )

    # Pre-seed an already-ingested Message-ID
    with SessionLocal() as session:
        create_inbound_reply(
            session,
            sender_email="allowed@example.com",
            raw_body="Existing",
            message_id="<dup-msg@example.com>",
        )

    fake_imap = FakeIMAP(
        {
            "10": build_raw_email(
                sender="allowed@example.com",
                subject="Re: Dup",
                plain_body="Duplicate message",
                message_id="<dup-msg@example.com>",
            ),
            "11": build_raw_email(
                sender="stranger@other.example.com",
                subject="Random",
                plain_body="Should be ignored by INGEST_ALLOWED_SENDERS",
                message_id="<stranger@other.example.com>",
            ),
            "12": build_raw_email(
                sender="ooo@example.com",
                subject="Re: AI Services",
                plain_body="Away until 2027-01-05.",
                message_id="<ooo-1@example.com>",
                extra_headers={"Auto-Submitted": "auto-replied"},
            ),
        }
    )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(
            cp,
            session_factory=SessionLocal,
            mock_llm=True,
            today_fn=lambda: FIXED_TODAY,
            settings=settings,
        )
        res = fetch_and_ingest_unseen(
            session_factory=SessionLocal,
            graph=graph,
            settings=settings,
            imap_factory=lambda host, port: fake_imap,
        )

    assert res.new == 1
    assert res.skipped == 1
    assert res.ignored == 1
    # Used BODY.PEEK[] (never RFC822) and marked ONLY the newly saved UID 12 as \Seen
    assert all("BODY.PEEK[]" in q for q in fake_imap.fetch_queries)
    assert fake_imap.marked_seen == ["12"]

    with SessionLocal() as session:
        saved = session.get(InboundReply, res.ingested_reply_ids[0])
        assert saved is not None
        assert saved.decided_by == "rule"
        assert saved.classification == "Out of Office"
        assert saved.current_status == "FOLLOW_UP_SCHEDULED"
        assert saved.follow_up_after == date(2027, 1, 5)


def test_imap_does_not_mark_seen_if_db_save_fails() -> None:
    settings = Settings(
        gmail_address="demo@example.com",
        gmail_app_password="secret-app-password",
    )
    fake_imap = FakeIMAP(
        {
            "20": build_raw_email(
                sender="lead@example.com",
                subject="Hello",
                plain_body="Interested!",
                message_id="<fail-save@example.com>",
            )
        }
    )

    def broken_session_factory():
        raise RuntimeError("Simulated DB outage")

    res = fetch_and_ingest_unseen(
        session_factory=broken_session_factory,  # type: ignore[arg-type]
        graph=None,
        settings=settings,
        imap_factory=lambda host, port: fake_imap,
    )

    assert res.new == 0
    assert len(res.errors) == 1
    # Crucial invariant: message MUST stay UNSEEN when DB save fails!
    assert fake_imap.marked_seen == []


# ---------------------------------------------------------------------------
# 3. Outbound SMTP & Send Guard tests (simulated, approval, suppression, allowlist, threading, failure)
# ---------------------------------------------------------------------------


def _seed_reply_and_draft(
    SessionLocal,
    *,
    sender: str = "prospect@example.com",
    approved: bool = True,
    message_id: str = "<orig-42@prospect.example.com>",
    subject: str = "AI Services Enquiry",
    body_email: str | None = "other-person@prospect.example.com",
):
    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email=sender,
            subject=subject,
            raw_body=f"Interested! Also cc {body_email}" if body_email else "Interested!",
            message_id=message_id,
        )
        reply.contact_email_in_body = body_email
        draft = ReplyDraft(
            reply_id=reply.id,
            draft_body="Thanks for reaching out! Please share your availability.",
            source_kb_ids=[1],
            unanswered_questions=[],
            approved_by="reviewer" if approved else None,
            approved_at=datetime.now(timezone.utc) if approved else None,
        )
        session.add(draft)
        session.flush()
        if approved:
            record_status_transition(session, reply, "APPROVED", "Approved by reviewer")
        session.commit()
        return reply.id, draft.id


def test_simulated_mode_sends_nothing_via_smtp() -> None:
    SessionLocal = make_test_db()
    reply_id, draft_id = _seed_reply_and_draft(SessionLocal)
    smtp_called = []

    def fail_if_called(*args, **kwargs):
        smtp_called.append(True)
        raise AssertionError("SMTP must NEVER be opened in SEND_MODE=simulated!")

    settings = Settings(send_mode="simulated", demo_mode=False)
    with SessionLocal() as session:
        reply = session.get(InboundReply, reply_id)
        draft = session.get(ReplyDraft, draft_id)
        assert reply is not None and draft is not None
        outcome = send_approved_reply(session, reply, draft, settings=settings, smtp_factory=fail_if_called)

    assert outcome.status == "SENT"
    assert outcome.sent is True
    assert smtp_called == []


def test_smtp_blocks_without_approval_suppressed_or_demo_allowlist() -> None:
    SessionLocal = make_test_db()
    fake_smtp = FakeSMTP()
    smtp_settings = Settings(
        gmail_address="demo@example.com",
        gmail_app_password="my-secret-password",
        send_mode="smtp",
        demo_mode=True,
        allowed_recipients="allowed@example.com",
    )

    # 1. Missing approval -> blocked
    r1, d1 = _seed_reply_and_draft(SessionLocal, sender="allowed@example.com", approved=False, message_id="<m1>")
    with SessionLocal() as session:
        out1 = send_approved_reply(
            session,
            session.get(InboundReply, r1),  # type: ignore[arg-type]
            session.get(ReplyDraft, d1),  # type: ignore[arg-type]
            settings=smtp_settings,
            smtp_factory=lambda *a, **kw: fake_smtp,
        )
        assert out1.status == "SEND_BLOCKED_NO_APPROVAL"

    # 2. Suppressed recipient -> blocked
    r2, d2 = _seed_reply_and_draft(SessionLocal, sender="allowed@example.com", approved=True, message_id="<m2>")
    with SessionLocal() as session:
        upsert_suppression(session, "allowed@example.com", "do_not_contact", "rule", "Opt out")
        session.commit()
        out2 = send_approved_reply(
            session,
            session.get(InboundReply, r2),  # type: ignore[arg-type]
            session.get(ReplyDraft, d2),  # type: ignore[arg-type]
            settings=smtp_settings,
            smtp_factory=lambda *a, **kw: fake_smtp,
        )
        assert out2.status == "SEND_BLOCKED_SUPPRESSED"

    # 3. Not in ALLOWED_RECIPIENTS when DEMO_MODE=true -> blocked
    r3, d3 = _seed_reply_and_draft(SessionLocal, sender="blocked@other.example.com", approved=True, message_id="<m3>")
    with SessionLocal() as session:
        out3 = send_approved_reply(
            session,
            session.get(InboundReply, r3),  # type: ignore[arg-type]
            session.get(ReplyDraft, d3),  # type: ignore[arg-type]
            settings=smtp_settings,
            smtp_factory=lambda *a, **kw: fake_smtp,
        )
        assert out3.status == "SEND_BLOCKED_DEMO_ALLOWLIST"

    # Zero SMTP messages sent across all 3 blocked cases
    assert fake_smtp.sent_messages == []


def test_smtp_send_sets_threading_headers_uses_original_sender_and_handles_failure() -> None:
    SessionLocal = make_test_db()
    r_ok, d_ok = _seed_reply_and_draft(
        SessionLocal,
        sender="allowed@example.com",
        approved=True,
        message_id="<orig-99@example.com>",
        subject="Agentic AI Pilot",
        body_email="body-different@example.com",
    )

    smtp_settings = Settings(
        gmail_address="demo@example.com",
        gmail_app_password="super-secret-password",
        send_mode="smtp",
        demo_mode=True,
        allowed_recipients="allowed@example.com",
    )
    fake_smtp = FakeSMTP()

    with SessionLocal() as session:
        out = send_approved_reply(
            session,
            session.get(InboundReply, r_ok),  # type: ignore[arg-type]
            session.get(ReplyDraft, d_ok),  # type: ignore[arg-type]
            settings=smtp_settings,
            smtp_factory=lambda *a, **kw: fake_smtp,
        )
        assert out.status == "SENT"
        assert out.sent is True

    assert len(fake_smtp.sent_messages) == 1
    sent = fake_smtp.sent_messages[0]
    assert sent["From"] == "demo@example.com"
    # MUST send to original sender, NOT body-extracted address!
    assert sent["To"] == "allowed@example.com"
    assert sent["Subject"] == "Re: Agentic AI Pilot"
    assert sent["In-Reply-To"] == "<orig-99@example.com>"
    assert sent["References"] == "<orig-99@example.com>"

    # Simulate SMTP auth failure -> SEND_FAILED recorded & secret scrubbed
    r_fail, d_fail = _seed_reply_and_draft(
        SessionLocal,
        sender="allowed@example.com",
        approved=True,
        message_id="<orig-100@example.com>",
    )
    failing_smtp = FakeSMTP(
        fail_with=smtplib.SMTPAuthenticationError(535, b"Bad credentials super-secret-password")
    )
    with SessionLocal() as session:
        out_fail = send_approved_reply(
            session,
            session.get(InboundReply, r_fail),  # type: ignore[arg-type]
            session.get(ReplyDraft, d_fail),  # type: ignore[arg-type]
            settings=smtp_settings,
            smtp_factory=lambda *a, **kw: failing_smtp,
        )
        assert out_fail.status == "SEND_FAILED"
        assert out_fail.sent is False
        assert out_fail.error is not None
        assert "super-secret-password" not in out_fail.error

        history = (
            session.execute(
                select(StatusHistory)
                .where(StatusHistory.reply_id == r_fail)
                .order_by(StatusHistory.id.asc())
            )
            .scalars()
            .all()
        )
        assert history[-1].to_status == "SEND_FAILED"


# ---------------------------------------------------------------------------
# 4. POST /mail/fetch FastAPI endpoint test
# ---------------------------------------------------------------------------


def test_api_mail_fetch_endpoint(tmp_path: Path) -> None:
    SessionLocal = make_test_db()
    fake_imap = FakeIMAP(
        {
            "1": build_raw_email(
                sender="lead@example.com",
                subject="Quick question",
                plain_body="Please remove me from your list.",
                message_id="<api-fetch-1@example.com>",
            )
        }
    )
    settings = Settings(
        gmail_address="demo@example.com",
        gmail_app_password="app-password",
        send_mode="simulated",
        demo_mode=False,
    )
    app = create_app(
        session_factory=SessionLocal,
        settings=settings,
        sqlite_checkpoint_path=tmp_path / "mail_api.sqlite",
        mock_llm=True,
        today_fn=lambda: FIXED_TODAY,
        auto_init_db=False,
        imap_factory=lambda host, port: fake_imap,
    )
    with TestClient(app) as client:
        resp = client.post("/mail/fetch")
        assert resp.status_code == 200
        body = resp.json()
        assert body["new"] == 1
        assert body["skipped"] == 0
        assert body["ignored"] == 0
        assert len(body["ingested_reply_ids"]) == 1

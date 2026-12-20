"""Unit tests for SQLAlchemy models and config loading (isolated in-memory SQLite)."""

from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
import pytest

from app.config import Settings, load_company_profile
from app.db.models import (
    Base,
    InboundReply,
    KBEntry,
    ReplyDraft,
    StatusHistory,
    SuppressionEntry,
)


def make_test_session():
    """Create an isolated in-memory SQLite database with all tables."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    return engine, Session()


def test_all_five_tables_exist() -> None:
    engine, session = make_test_session()
    try:
        table_names = set(inspect(engine).get_table_names())
        assert table_names == {
            "inbound_replies",
            "reply_drafts",
            "status_history",
            "suppression_list",
            "kb_entries",
        }
    finally:
        session.close()


def test_insert_read_delete_roundtrip() -> None:
    _, session = make_test_session()
    try:
        reply = InboundReply(
            sender_email="prospect@example.com",
            subject="Interested in AI Services",
            raw_body="Can we discuss generative AI?",
            message_id="<msg-001@example.com>",
            source="outreach_reply",
            current_status="RECEIVED",
        )
        session.add(reply)
        session.commit()

        draft = ReplyDraft(
            reply_id=reply.id,
            draft_body="Thanks for writing! Please share your availability.",
            source_kb_ids=[1],
            unanswered_questions=[],
        )
        history = StatusHistory(
            reply_id=reply.id,
            from_status=None,
            to_status="RECEIVED",
            note="Inbound email recorded",
        )
        kb = KBEntry(
            title="AI/ML Overview",
            content="AI Services builds custom AI/ML and agentic systems.",
            review_status="approved",
            active=True,
        )
        suppression = SuppressionEntry(
            email="optout@example.com",
            type="do_not_contact",
            reason="Explicit unsubscribe",
            source="rule",
            active=True,
        )
        session.add_all([draft, history, kb, suppression])
        session.commit()

        loaded = session.get(InboundReply, reply.id)
        assert loaded is not None
        assert len(loaded.drafts) == 1
        assert len(loaded.status_history) == 1

        session.delete(loaded)
        session.commit()
        assert session.get(InboundReply, reply.id) is None
    finally:
        session.close()


def test_suppression_email_is_unique() -> None:
    _, session = make_test_session()
    try:
        session.add(
            SuppressionEntry(
                email="dup@example.com",
                type="do_not_contact",
                source="rule",
            )
        )
        session.commit()

        session.add(
            SuppressionEntry(
                email="dup@example.com",
                type="not_interested",
                source="human",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
    finally:
        session.close()


def test_company_profile_loads_without_hardcoded_email() -> None:
    settings = Settings(gmail_address="demo-test@example.com")
    profile = load_company_profile(settings)
    assert profile.company_name == "AI Services"
    assert profile.sign_off == "AI Services Team"
    assert profile.contact_email == "demo-test@example.com"
    assert profile.tone.max_words == 150
    assert profile.tone.no_calendar_link is True

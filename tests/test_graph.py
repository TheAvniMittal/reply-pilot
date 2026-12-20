"""Tests for the Step 5 LangGraph workflow (app/agent/graph.py) using mock LLM & SqliteSaver."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.agent.graph import (
    build_graph,
    create_inbound_reply,
    managed_checkpointer,
    resume_workflow,
    start_workflow,
    upsert_suppression,
)
from app.agent.llm import LLMClient
from app.config import Settings
from app.db.models import (
    Base,
    InboundReply,
    KBEntry,
    ReplyDraft,
    StatusHistory,
    SuppressionEntry,
)
from app.schemas import Label


FIXED_TODAY = date(2026, 12, 18)
TEST_SETTINGS = Settings(demo_mode=False, send_mode="simulated")


def make_test_db():
    """Create an isolated in-memory SQLite SQLAlchemy database with all tables."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def seed_approved_kb(SessionLocal) -> int:
    """Insert one active, approved KB entry and return its ID."""
    with SessionLocal() as session:
        kb = KBEntry(
            title="AI Services Overview",
            content="AI Services delivers AI/ML, generative AI, agentic systems, analytics, and custom software.",
            category="services",
            review_status="approved",
            active=True,
        )
        session.add(kb)
        session.commit()
        return kb.id


def get_statuses(SessionLocal, reply_id: int) -> list[str]:
    """Return ordered list of to_status values from status_history for a reply."""
    with SessionLocal() as session:
        rows = (
            session.execute(
                select(StatusHistory)
                .where(StatusHistory.reply_id == reply_id)
                .order_by(StatusHistory.id.asc())
            )
            .scalars()
            .all()
        )
        return [r.to_status for r in rows]


def make_fixed_llm(payload: dict) -> LLMClient:
    """Create a mock LLMClient that always returns a fixed Extraction JSON payload."""
    return LLMClient(mock=True, mock_handler=lambda m, model, attempt: json.dumps(payload))


# ---------------------------------------------------------------------------
# 1. Stage 1 & automatic terminal paths (no drafts, no interrupts)
# ---------------------------------------------------------------------------


def test_unsubscribe_rule_suppresses_immediately_with_no_draft() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="optout@example.com",
            subject="Re: AI Services",
            raw_body="Please remove me from your list.",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        result = start_workflow(graph, reply.id)

    assert "__interrupt__" not in result
    assert result["current_status"] == "SUPPRESSED"
    assert get_statuses(SessionLocal, reply.id) == ["RECEIVED", "CLASSIFIED_BY_RULE", "SUPPRESSED"]

    with SessionLocal() as session:
        drafts = session.execute(select(ReplyDraft)).scalars().all()
        assert drafts == []
        supp = session.execute(select(SuppressionEntry)).scalar_one()
        assert supp.email == "optout@example.com"
        assert supp.type == "do_not_contact"
        assert supp.source == "rule"
        assert supp.active is True


def test_explicit_opt_out_beats_follow_up_date() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    llm = make_fixed_llm(
        {
            "label": "Unsubscribe",
            "name": None,
            "company": None,
            "intent": "Wants to unsubscribe despite mentioning next year.",
            "meeting_time_requested": None,
            "questions_asked": [],
            "follow_up_after": "2027-06-01",
            "follow_up_phrase": "maybe June 2027",
            "off_topic": False,
        }
    )

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="optout-date@example.com",
            subject="Re: AI Services",
            raw_body=(
                "Please unsubscribe me from your outreach list and maybe check back "
                "in June 2027 if anything changes, though I'd rather not receive emails."
            ),
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, llm_client=llm, today_fn=lambda: FIXED_TODAY)
        result = start_workflow(graph, reply.id)

    assert result["current_status"] == "SUPPRESSED"
    assert get_statuses(SessionLocal, reply.id) == ["RECEIVED", "CLASSIFIED_BY_LLM", "SUPPRESSED"]


def test_ooo_with_return_date_schedules_followup_with_no_draft() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="ooo@example.com",
            subject="Automatic reply: AI Services",
            raw_body="I am out of office until January 5, 2027.",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        result = start_workflow(graph, reply.id)

    assert "__interrupt__" not in result
    assert result["current_status"] == "FOLLOW_UP_SCHEDULED"
    assert get_statuses(SessionLocal, reply.id) == [
        "RECEIVED",
        "CLASSIFIED_BY_RULE",
        "FOLLOW_UP_SCHEDULED",
    ]
    with SessionLocal() as session:
        loaded = session.get(InboundReply, reply.id)
        assert loaded is not None and loaded.follow_up_after == date(2027, 1, 5)
        assert session.execute(select(ReplyDraft)).scalars().all() == []


def test_not_interested_with_followup_date_schedules_followup() -> None:
    SessionLocal = make_test_db()
    llm = make_fixed_llm(
        {
            "label": "Not Interested",
            "name": "Martin",
            "company": "NordicFreight",
            "intent": "Deferring until Q2.",
            "meeting_time_requested": None,
            "questions_asked": [],
            "follow_up_after": "2027-04-01",
            "follow_up_phrase": "next quarter",
            "off_topic": False,
        }
    )

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="martin@example.com",
            subject="Re: AI Services",
            raw_body="Not now, check back next quarter.",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, llm_client=llm, today_fn=lambda: FIXED_TODAY)
        result = start_workflow(graph, reply.id)

    assert result["current_status"] == "FOLLOW_UP_SCHEDULED"
    assert get_statuses(SessionLocal, reply.id) == [
        "RECEIVED",
        "CLASSIFIED_BY_LLM",
        "FOLLOW_UP_SCHEDULED",
    ]


# ---------------------------------------------------------------------------
# 2. KB gate & Human Review (approve / edit_and_approve / reject)
# ---------------------------------------------------------------------------


def test_zero_approved_kb_blocks_draft_with_status_draft_blocked_no_kb() -> None:
    SessionLocal = make_test_db()
    # Add only a pending_review KB entry — NOT approved!
    with SessionLocal() as session:
        session.add(
            KBEntry(
                title="Unapproved Draft",
                content="Pending text",
                review_status="pending_review",
                active=True,
            )
        )
        reply = create_inbound_reply(
            session,
            sender_email="lead@example.com",
            subject="Re: AI Services",
            raw_body="Interested! Can we book a quick intro call next week?",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        result = start_workflow(graph, reply.id)

    assert "__interrupt__" not in result
    assert result["current_status"] == "DRAFT_BLOCKED_NO_KB"
    assert get_statuses(SessionLocal, reply.id) == [
        "RECEIVED",
        "CLASSIFIED_BY_LLM",
        "DRAFT_BLOCKED_NO_KB",
    ]
    with SessionLocal() as session:
        assert session.execute(select(ReplyDraft)).scalars().all() == []


def test_interested_interrupts_for_human_review_and_approve_sends() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="nina@cobaltlabs.example.com",
            subject="Enquiry: LLM Assistant",
            raw_body="Interested in an intro call next week. Loop in ops@cobaltlabs.example.com.",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)

        # Phase 1: runs up to human_review interrupt()
        paused = start_workflow(graph, reply.id)
        assert "__interrupt__" in paused
        interrupt_payload = paused["__interrupt__"][0].value
        assert interrupt_payload["type"] == "human_review"
        assert interrupt_payload["contact_email_in_body"] == "ops@cobaltlabs.example.com"
        assert interrupt_payload["email_mismatch"] is True
        assert get_statuses(SessionLocal, reply.id) == [
            "RECEIVED",
            "CLASSIFIED_BY_LLM",
            "AWAITING_APPROVAL",
        ]

        # Phase 2: resume with approve
        resumed = resume_workflow(
            graph,
            reply.id,
            {"action": "approve", "approved_by": "reviewer-1"},
        )
        assert "__interrupt__" not in resumed
        assert resumed["current_status"] == "SENT"

    # Verify NO duplicate AWAITING_APPROVAL entry when human_review re-executed on resume
    assert get_statuses(SessionLocal, reply.id) == [
        "RECEIVED",
        "CLASSIFIED_BY_LLM",
        "AWAITING_APPROVAL",
        "APPROVED",
        "SENT",
    ]
    with SessionLocal() as session:
        draft = session.execute(select(ReplyDraft)).scalar_one()
        assert draft.approved_by == "reviewer-1"
        assert draft.approved_at is not None
        assert draft.sent_at is not None


def test_human_review_edit_and_approve_and_reject() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        reply_edit = create_inbound_reply(
            session,
            sender_email="info@example.com",
            subject="Re: AI Services",
            raw_body="Could you share more details on your analytics stack?",
        )
        reply_reject = create_inbound_reply(
            session,
            sender_email="info2@example.com",
            subject="Re: AI Services",
            raw_body="Can you share case studies?",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)

        # edit_and_approve path
        paused1 = start_workflow(graph, reply_edit.id)
        assert "__interrupt__" in paused1
        res1 = resume_workflow(
            graph,
            reply_edit.id,
            {
                "action": "edit_and_approve",
                "edited_body": "Hi! Thanks for asking—please share your availability and our team will confirm.",
                "approved_by": "editor-1",
            },
        )
        assert res1["current_status"] == "SENT"

        # reject path
        paused2 = start_workflow(graph, reply_reject.id)
        assert "__interrupt__" in paused2
        res2 = resume_workflow(
            graph,
            reply_reject.id,
            {"action": "reject", "note": "Need technical lead input first"},
        )
        assert res2["current_status"] == "REJECTED"

    with SessionLocal() as session:
        d1 = session.execute(select(ReplyDraft).where(ReplyDraft.reply_id == reply_edit.id)).scalar_one()
        assert d1.edited_body is not None and "availability" in d1.edited_body
        assert d1.sent_at is not None

        d2 = session.execute(select(ReplyDraft).where(ReplyDraft.reply_id == reply_reject.id)).scalar_one()
        assert d2.approved_at is None
        assert d2.sent_at is None


def test_finalize_send_blocks_if_sender_suppressed_while_awaiting_approval() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="late-optout@example.com",
            subject="Re: AI Services",
            raw_body="Interested! Let's schedule an intro call.",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        paused = start_workflow(graph, reply.id)
        assert "__interrupt__" in paused

        # Sender opts out via another channel BEFORE reviewer clicks approve
        with SessionLocal() as session:
            upsert_suppression(
                session,
                email="late-optout@example.com",
                suppression_type="do_not_contact",
                source="human",
                reason="Opted out before approval",
            )
            session.commit()

        resumed = resume_workflow(
            graph,
            reply.id,
            {"action": "approve", "approved_by": "reviewer-1"},
        )
        assert resumed["current_status"] == "SEND_BLOCKED_SUPPRESSED"

    with SessionLocal() as session:
        draft = session.execute(select(ReplyDraft)).scalar_one()
        assert draft.sent_at is None
        assert draft.send_error is not None and "suppression" in draft.send_error.lower()


# ---------------------------------------------------------------------------
# 3. Human Triage (all 4 actions: suppress / snooze / manual_email / reclassify)
# ---------------------------------------------------------------------------


def test_human_triage_all_four_actions_and_reclassify_loop() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    with SessionLocal() as session:
        r_suppress = create_inbound_reply(session, "t1@example.com", "No thanks, not a fit.")
        r_snooze = create_inbound_reply(session, "t2@example.com", "Not looking at vendors right now.")
        r_manual = create_inbound_reply(session, "t3@example.com", "We already built this internally.")
        r_reclass = create_inbound_reply(session, "t4@example.com", "Pass on this.")

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)

        # Action 1: suppress
        p1 = start_workflow(graph, r_suppress.id)
        assert p1["__interrupt__"][0].value["type"] == "human_triage"
        out1 = resume_workflow(
            graph, r_suppress.id, {"action": "suppress", "reason": "Confirmed not interested"}
        )
        assert out1["current_status"] == "SUPPRESSED"
        # Ensure NO duplicate PENDING_TRIAGE on resume
        assert get_statuses(SessionLocal, r_suppress.id) == [
            "RECEIVED",
            "CLASSIFIED_BY_LLM",
            "PENDING_TRIAGE",
            "SUPPRESSED",
        ]

        # Action 2: snooze
        p2 = start_workflow(graph, r_snooze.id)
        assert p2["__interrupt__"][0].value["type"] == "human_triage"
        out2 = resume_workflow(
            graph, r_snooze.id, {"action": "snooze", "follow_up_after": "2027-03-15"}
        )
        assert out2["current_status"] == "FOLLOW_UP_SCHEDULED"

        # Action 3: manual_email
        p3 = start_workflow(graph, r_manual.id)
        assert p3["__interrupt__"][0].value["type"] == "human_triage"
        out3 = resume_workflow(
            graph,
            r_manual.id,
            {
                "action": "manual_email",
                "body": "Understood—thanks for letting us know! Wishing your team all the best.",
                "approved_by": "human-owner",
            },
        )
        assert out3["current_status"] == "SENT"

        # Action 4: reclassify -> Interested -> check_kb -> draft_reply -> human_review -> approve -> SENT
        p4 = start_workflow(graph, r_reclass.id)
        assert p4["__interrupt__"][0].value["type"] == "human_triage"
        p4_review = resume_workflow(
            graph,
            r_reclass.id,
            {"action": "reclassify", "new_label": Label.INTERESTED.value},
        )
        assert "__interrupt__" in p4_review
        assert p4_review["__interrupt__"][0].value["type"] == "human_review"

        out4 = resume_workflow(
            graph,
            r_reclass.id,
            {"action": "approve", "approved_by": "human-owner"},
        )
        assert out4["current_status"] == "SENT"
        assert get_statuses(SessionLocal, r_reclass.id) == [
            "RECEIVED",
            "CLASSIFIED_BY_LLM",
            "PENDING_TRIAGE",
            "RECLASSIFIED",
            "AWAITING_APPROVAL",
            "APPROVED",
            "SENT",
        ]


def test_off_topic_routes_to_human_triage_with_no_draft() -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)

    llm = make_fixed_llm(
        {
            "label": "Not Interested",
            "name": "Vendor",
            "company": "PromoCo",
            "intent": "Unsolicited SEO vendor pitch.",
            "meeting_time_requested": None,
            "questions_asked": [],
            "follow_up_after": None,
            "follow_up_phrase": None,
            "off_topic": True,
        }
    )

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="seo-vendor@example.com",
            subject="Rank #1 on Google!",
            raw_body="Buy backlinks today for huge traffic!",
        )

    with managed_checkpointer(sqlite_path=":memory:") as cp:
        graph = build_graph(cp, session_factory=SessionLocal, llm_client=llm, today_fn=lambda: FIXED_TODAY)
        paused = start_workflow(graph, reply.id)

    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "human_triage"
    assert paused["__interrupt__"][0].value["off_topic"] is True
    with SessionLocal() as session:
        assert session.execute(select(ReplyDraft)).scalars().all() == []


# ---------------------------------------------------------------------------
# 4. Durability check: resume across two separate graph instances (SqliteSaver file)
# ---------------------------------------------------------------------------


def test_checkpoint_persists_across_graph_restarts(tmp_path: Path) -> None:
    SessionLocal = make_test_db()
    seed_approved_kb(SessionLocal)
    checkpoint_file = tmp_path / "checkpoints.sqlite"

    with SessionLocal() as session:
        reply = create_inbound_reply(
            session,
            sender_email="durable@example.com",
            subject="Re: AI Services",
            raw_body="Interested! Let's talk next Tuesday.",
        )

    # First process: start workflow and pause at human_review
    with managed_checkpointer(sqlite_path=checkpoint_file) as cp1:
        g1 = build_graph(cp1, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        paused = start_workflow(g1, reply.id)
        assert "__interrupt__" in paused

    # Second process (brand new graph + checkpointer connection): resume by thread_id=str(reply.id)
    with managed_checkpointer(sqlite_path=checkpoint_file) as cp2:
        g2 = build_graph(cp2, session_factory=SessionLocal, mock_llm=True, today_fn=lambda: FIXED_TODAY, settings=TEST_SETTINGS)
        resumed = resume_workflow(
            g2,
            reply.id,
            {"action": "approve", "approved_by": "restart-reviewer"},
        )
        assert resumed["current_status"] == "SENT"

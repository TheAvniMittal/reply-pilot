"""LangGraph workflow for ReplyPilot (app/agent/graph.py).

Architecture:
- StateGraph backed by PostgresSaver (Neon PostgreSQL) with SqliteSaver fallback.
- thread_id == str(reply_id), so each inbound email has its own durable checkpoint thread.
- Two human-in-the-loop pause points using LangGraph interrupt():
    1. human_triage  (actions: suppress / snooze / manual_email / reclassify)
    2. human_review  (actions: approve / edit_and_approve / reject)
- Each interrupt() lives in its own small node. All DB transitions BEFORE an interrupt
  happen in the previous node (route / draft_reply), so when LangGraph re-executes the
  interrupt node from the top on Command(resume={...}), nothing is duplicated.
- Every state change is recorded in the status_history table.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
import smtplib
import sqlite3
from typing import Any, Iterator, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.classify import (
    classify_and_extract,
    extract_body_emails,
    select_contact_email,
)
from app.agent.draft import generate_draft
from app.agent.llm import LLMClient
from app.agent.rules import evaluate_rules, strip_quoted_and_signature
from app.config import PROJECT_ROOT, Settings, get_settings
from app.db.models import (
    InboundReply,
    KBEntry,
    ReplyDraft,
    StatusHistory,
    SuppressionEntry,
)
from app.db.session import SessionLocal
from app.mail.smtp_client import send_approved_reply
from app.schemas import Label


DEFAULT_CHECKPOINT_SQLITE = PROJECT_ROOT / "data" / "checkpoints.sqlite"


# ---------------------------------------------------------------------------
# Graph State (JSON/msgpack-safe primitives only)
# ---------------------------------------------------------------------------


class ReplyState(TypedDict, total=False):
    """State persisted in the LangGraph checkpointer across nodes and interrupts."""

    # Inbound email fields
    reply_id: int
    sender_email: str
    reply_to: str | None
    subject: str | None
    raw_body: str
    headers: dict[str, str]
    message_id: str | None
    in_reply_to: str | None
    source: str

    # Ingestion & safety checks
    body_emails_found: list[str]
    contact_email_in_body: str | None
    email_mismatch: bool
    already_suppressed: bool

    # Classification & extraction
    classification: str | None
    decided_by: str | None
    rule_reason: str | None
    extracted_json: dict[str, Any] | None
    off_topic: bool
    follow_up_after: str | None  # ISO date YYYY-MM-DD (string for clean checkpointing)
    follow_up_phrase: str | None

    # Routing & KB
    route_target: str | None
    approved_kb_entries: list[dict[str, Any]]
    draft_id: int | None
    draft_body: str | None
    source_kb_ids: list[int]
    unanswered_questions: list[str]
    guardrail_warnings: list[str]

    # Human decisions (set after interrupt() resumes)
    triage_next: str | None
    review_next: str | None

    # Final status
    current_status: str


# ---------------------------------------------------------------------------
# Database Helpers (every transition writes to status_history)
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def record_status_transition(
    session: Session,
    reply: InboundReply,
    to_status: str,
    note: str | None = None,
) -> None:
    """Update reply.current_status and append a matching StatusHistory audit row."""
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


def is_actively_suppressed(session: Session, email: str) -> bool:
    """Return True if an email address has an active row in suppression_list."""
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


def upsert_suppression(
    session: Session,
    email: str,
    suppression_type: Literal["do_not_contact", "not_interested"],
    source: Literal["rule", "llm", "human"],
    reason: str,
) -> SuppressionEntry:
    """Insert or reactivate a suppression_list entry (never creates duplicate emails)."""
    normalized = email.strip().lower()
    existing = session.execute(
        select(SuppressionEntry).where(SuppressionEntry.email == normalized)
    ).scalar_one_or_none()

    if existing is not None:
        # Escalate to do_not_contact if requested; always reactivate
        if suppression_type == "do_not_contact":
            existing.type = "do_not_contact"
        existing.active = True
        existing.source = source
        existing.reason = reason
        return existing

    entry = SuppressionEntry(
        email=normalized,
        type=suppression_type,
        reason=reason,
        source=source,
        active=True,
    )
    session.add(entry)
    return entry


def create_inbound_reply(
    session: Session,
    sender_email: str,
    raw_body: str,
    subject: str | None = None,
    reply_to: str | None = None,
    message_id: str | None = None,
    in_reply_to: str | None = None,
    source: Literal["outreach_reply", "inbound_enquiry"] = "outreach_reply",
) -> InboundReply:
    """Create the InboundReply row first so its DB primary key can be used as thread_id."""
    reply = InboundReply(
        sender_email=sender_email.strip().lower(),
        reply_to=reply_to.strip().lower() if reply_to else None,
        subject=subject,
        raw_body=raw_body,
        message_id=message_id,
        in_reply_to=in_reply_to,
        source=source,
        current_status="RECEIVED",
    )
    session.add(reply)
    session.flush()
    session.add(
        StatusHistory(
            reply_id=reply.id,
            from_status=None,
            to_status="RECEIVED",
            note=f"Inbound email saved (source={source})",
        )
    )
    session.commit()
    session.refresh(reply)
    return reply


# ---------------------------------------------------------------------------
# Checkpointer Factory (PostgresSaver on Neon, SqliteSaver fallback)
# ---------------------------------------------------------------------------


def _ensure_postgres_sslmode(url: str) -> str:
    """Ensure sslmode=require is present in a Neon PostgreSQL connection string."""
    if "sslmode=" in url.lower():
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}sslmode=require"


@contextmanager
def managed_checkpointer(
    settings: Settings | None = None,
    sqlite_path: str | Path | None = None,
) -> Iterator[BaseCheckpointSaver]:
    """Yield an initialized PostgresSaver (Neon) or SqliteSaver (fallback) checkpointer.

    PostgresSaver requires a one-time setup() call (with autocommit=True) to create
    its checkpoint tables on PostgreSQL.
    """
    active_settings = settings or get_settings()

    if active_settings.is_postgres and sqlite_path is None:
        conninfo = _ensure_postgres_sslmode(active_settings.database_url.strip())
        pool = ConnectionPool(
            conninfo=conninfo,
            max_size=5,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            check=ConnectionPool.check_connection,
            open=True,
        )
        try:
            saver = PostgresSaver(pool)
            saver.setup()
            yield saver
        finally:
            pool.close()
        return

    # SQLite fallback (persistent file by default, or ":memory:" / temp path in tests)
    target = str(sqlite_path) if sqlite_path is not None else str(DEFAULT_CHECKPOINT_SQLITE)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Graph Builder (11 nodes)
# ---------------------------------------------------------------------------


def build_graph(
    checkpointer: BaseCheckpointSaver,
    session_factory: sessionmaker[Session] = SessionLocal,
    llm_client: LLMClient | None = None,
    draft_llm_client: LLMClient | None = None,
    mock_llm: bool = False,
    today_fn: Callable[[], date] = date.today,
    settings: Settings | None = None,
    smtp_factory: Callable[..., Any] = smtplib.SMTP_SSL,
):
    """Build and compile the ReplyPilot LangGraph StateGraph."""
    active_settings = settings or get_settings()

    # 1. INGEST: save (if needed), regex body emails, suppression check on sender
    def ingest(state: ReplyState) -> dict[str, Any]:
        with session_factory() as session:
            reply_id = state.get("reply_id")
            if reply_id is not None:
                reply = session.get(InboundReply, reply_id)
                if reply is None:
                    raise ValueError(f"InboundReply id={reply_id} not found in database.")
                sender_email = reply.sender_email
                raw_body = reply.raw_body
                subject = reply.subject
                reply_to = reply.reply_to
            else:
                sender_email = str(state["sender_email"]).strip().lower()
                raw_body = str(state["raw_body"])
                subject = state.get("subject")
                reply_to = state.get("reply_to")
                reply = create_inbound_reply(
                    session=session,
                    sender_email=sender_email,
                    raw_body=raw_body,
                    subject=subject,
                    reply_to=reply_to,
                    message_id=state.get("message_id"),
                    in_reply_to=state.get("in_reply_to"),
                    source=state.get("source", "outreach_reply"),  # type: ignore[arg-type]
                )
                reply_id = reply.id

            # Find & validate email addresses inside the cleaned body via regex (never LLM)
            cleaned_body = strip_quoted_and_signature(raw_body)
            body_emails = extract_body_emails(cleaned_body)
            contact_email, mismatch = select_contact_email(body_emails, sender_email)
            reply.contact_email_in_body = contact_email

            # Check active suppression list on sender_email
            suppressed = is_actively_suppressed(session, sender_email)
            session.commit()

        return {
            "reply_id": reply_id,
            "sender_email": sender_email,
            "reply_to": reply_to,
            "subject": subject,
            "raw_body": raw_body,
            "body_emails_found": body_emails,
            "contact_email_in_body": contact_email,
            "email_mismatch": mismatch,
            "already_suppressed": suppressed,
            "current_status": "RECEIVED",
        }

    # 2. RULE_TRIAGE: Stage 1 conservative pure-Python rules
    def rule_triage(state: ReplyState) -> dict[str, Any]:
        email_payload = {
            "subject": state.get("subject") or "",
            "raw_body": state.get("raw_body") or "",
            "headers": state.get("headers") or {},
        }
        result = evaluate_rules(email_payload, reference_date=today_fn())
        if result.label is None:
            return {"classification": None, "decided_by": None, "rule_reason": None}

        follow_up_iso = result.return_date.isoformat() if result.return_date else None
        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            reply.classification = result.label.value
            reply.decided_by = "rule"
            reply.follow_up_after = result.return_date
            reply.off_topic = False
            record_status_transition(
                session,
                reply,
                to_status="CLASSIFIED_BY_RULE",
                note=f"Stage 1 classified as {result.label.value} ({result.reason})",
            )
            session.commit()

        return {
            "classification": result.label.value,
            "decided_by": "rule",
            "rule_reason": result.reason,
            "off_topic": False,
            "follow_up_after": follow_up_iso,
            "follow_up_phrase": None,
            "current_status": "CLASSIFIED_BY_RULE",
        }

    def after_rule_triage(state: ReplyState) -> Literal["route", "llm_classify"]:
        return "route" if state.get("classification") is not None else "llm_classify"

    # 3. LLM_CLASSIFY: Stage 2 LLM classification + structured extraction
    def llm_classify(state: ReplyState) -> dict[str, Any]:
        email_payload = {
            "sender_email": state["sender_email"],
            "subject": state.get("subject") or "",
            "raw_body": state.get("raw_body") or "",
        }
        output = classify_and_extract(
            email_payload,
            today=today_fn(),
            llm_client=llm_client,
            mock=mock_llm if llm_client is None else llm_client.mock,
        )
        extraction = output.extraction
        extracted_dict = extraction.model_dump(mode="json")
        follow_up_iso = extraction.follow_up_after.isoformat() if extraction.follow_up_after else None

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            reply.classification = extraction.label.value
            reply.decided_by = "llm"
            reply.extracted_json = extracted_dict
            reply.contact_email_in_body = extraction.contact_email_in_body
            reply.off_topic = extraction.off_topic
            reply.follow_up_after = extraction.follow_up_after
            record_status_transition(
                session,
                reply,
                to_status="CLASSIFIED_BY_LLM",
                note=(
                    f"Stage 2 ({output.model_used}) classified as {extraction.label.value}"
                    + (" [off_topic=true]" if extraction.off_topic else "")
                ),
            )
            session.commit()

        return {
            "classification": extraction.label.value,
            "decided_by": "llm",
            "extracted_json": extracted_dict,
            "contact_email_in_body": extraction.contact_email_in_body,
            "body_emails_found": output.body_emails_found,
            "email_mismatch": output.email_mismatch,
            "off_topic": extraction.off_topic,
            "follow_up_after": follow_up_iso,
            "follow_up_phrase": extraction.follow_up_phrase,
            "current_status": "CLASSIFIED_BY_LLM",
        }

    # 4. ROUTE: deterministic policy router enforcing all hard rules
    def route(state: ReplyState) -> dict[str, Any]:
        label = state.get("classification")
        off_topic = bool(state.get("off_topic", False))
        follow_up_after = state.get("follow_up_after")

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            # Re-check live suppression state (in case a human un-suppressed before reclassify)
            suppressed_now = is_actively_suppressed(session, reply.sender_email)

            # Hard rule: explicit opt-out (Unsubscribe) ALWAYS beats follow-up date & off_topic
            if label == Label.UNSUBSCRIBE.value:
                return {"route_target": "suppress_now", "already_suppressed": suppressed_now}

            # Hard rule: off_topic=true -> human triage, NO draft
            if off_topic:
                record_status_transition(
                    session,
                    reply,
                    to_status="PENDING_TRIAGE",
                    note="Marked off_topic=true; routed to human triage (no draft).",
                )
                session.commit()
                return {
                    "route_target": "human_triage",
                    "already_suppressed": suppressed_now,
                    "current_status": "PENDING_TRIAGE",
                }

            # Hard rule: never draft/send to an actively suppressed sender
            if suppressed_now:
                record_status_transition(
                    session,
                    reply,
                    to_status="PENDING_TRIAGE",
                    note="Sender is on active suppression list; routed to human triage (no draft).",
                )
                session.commit()
                return {
                    "route_target": "human_triage",
                    "already_suppressed": True,
                    "current_status": "PENDING_TRIAGE",
                }

            # Interested / Needs More Info -> check KB before drafting
            if label in {Label.INTERESTED.value, Label.NEEDS_MORE_INFO.value}:
                return {"route_target": "check_kb", "already_suppressed": False}

            # Not Interested or Out of Office WITH a follow-up date -> schedule follow-up, NO draft
            if label in {Label.NOT_INTERESTED.value, Label.OUT_OF_OFFICE.value} and follow_up_after:
                return {"route_target": "schedule_followup", "already_suppressed": False}

            # Not Interested (or OOO) WITHOUT a follow-up date -> PENDING_TRIAGE, NO draft
            record_status_transition(
                session,
                reply,
                to_status="PENDING_TRIAGE",
                note=f"{label} without follow-up date; awaiting human triage (no draft).",
            )
            session.commit()
            return {
                "route_target": "human_triage",
                "already_suppressed": False,
                "current_status": "PENDING_TRIAGE",
            }

    def route_selector(
        state: ReplyState,
    ) -> Literal["suppress_now", "schedule_followup", "human_triage", "check_kb"]:
        target = state["route_target"]
        assert target in {"suppress_now", "schedule_followup", "human_triage", "check_kb"}
        return target  # type: ignore[return-value]

    # 5. SUPPRESS_NOW: immediate do_not_contact suppression for Unsubscribe (no draft)
    def suppress_now(state: ReplyState) -> dict[str, Any]:
        decided_by = state.get("decided_by") or "llm"
        source_val: Literal["rule", "llm", "human"] = (
            decided_by if decided_by in {"rule", "llm", "human"} else "llm"  # type: ignore[assignment]
        )
        reason = state.get("rule_reason") or "Explicit opt-out / Unsubscribe"

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            upsert_suppression(
                session,
                email=reply.sender_email,
                suppression_type="do_not_contact",
                source=source_val,
                reason=reason,
            )
            record_status_transition(
                session,
                reply,
                to_status="SUPPRESSED",
                note=f"Added to suppression_list (do_not_contact, source={source_val}): {reason}",
            )
            session.commit()

        return {"current_status": "SUPPRESSED", "already_suppressed": True}

    # 6. SCHEDULE_FOLLOWUP: record follow-up date and stop (no draft)
    def schedule_followup(state: ReplyState) -> dict[str, Any]:
        follow_up_iso = state.get("follow_up_after")
        follow_up_dt = date.fromisoformat(follow_up_iso) if follow_up_iso else None
        phrase = state.get("follow_up_phrase")

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            if follow_up_dt is not None:
                reply.follow_up_after = follow_up_dt
            note = f"Follow-up scheduled after {follow_up_iso}"
            if phrase:
                note += f" (phrase: '{phrase}')"
            record_status_transition(
                session,
                reply,
                to_status="FOLLOW_UP_SCHEDULED",
                note=note,
            )
            session.commit()

        return {"current_status": "FOLLOW_UP_SCHEDULED"}

    # 7. HUMAN_TRIAGE (interrupt): small, re-runnable pause node for triage decisions
    def human_triage(state: ReplyState) -> dict[str, Any]:
        # Pure payload construction BEFORE interrupt() -> 100% safe to re-run on resume!
        payload = {
            "type": "human_triage",
            "reply_id": state["reply_id"],
            "sender_email": state["sender_email"],
            "subject": state.get("subject"),
            "classification": state.get("classification"),
            "off_topic": state.get("off_topic", False),
            "already_suppressed": state.get("already_suppressed", False),
            "contact_email_in_body": state.get("contact_email_in_body"),
            "email_mismatch": state.get("email_mismatch", False),
            "allowed_actions": ["suppress", "snooze", "manual_email", "reclassify"],
        }

        # Graph pauses here and saves checkpoint. On Command(resume={...}),
        # LangGraph re-runs this node and interrupt() returns the resume dict.
        decision: dict[str, Any] = interrupt(payload)
        action = str(decision.get("action", "")).strip().lower()

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None

            if action == "suppress":
                supp_type = decision.get("suppression_type", "not_interested")
                if supp_type not in {"do_not_contact", "not_interested"}:
                    raise ValueError(f"Invalid suppression_type: {supp_type}")
                reason = str(decision.get("reason") or "Suppressed by human during triage")
                upsert_suppression(
                    session,
                    email=reply.sender_email,
                    suppression_type=supp_type,
                    source="human",
                    reason=reason,
                )
                record_status_transition(
                    session,
                    reply,
                    to_status="SUPPRESSED",
                    note=f"Human triage: suppress ({supp_type}) — {reason}",
                )
                session.commit()
                return {"triage_next": "end", "current_status": "SUPPRESSED", "already_suppressed": True}

            if action == "snooze":
                raw_date = decision.get("follow_up_after")
                if not raw_date:
                    raise ValueError("snooze action requires 'follow_up_after' (YYYY-MM-DD).")
                parsed_date = date.fromisoformat(str(raw_date))
                reply.follow_up_after = parsed_date
                session.commit()
                return {
                    "triage_next": "schedule_followup",
                    "follow_up_after": parsed_date.isoformat(),
                    "follow_up_phrase": str(decision.get("note") or "human snooze"),
                }

            if action == "manual_email":
                body = str(decision.get("body") or "").strip()
                approved_by = str(decision.get("approved_by") or "").strip()
                if not body:
                    raise ValueError("manual_email action requires non-empty 'body'.")
                if not approved_by:
                    raise ValueError("manual_email action requires 'approved_by'.")

                # Hard rule: never send to an active suppression-list address
                if is_actively_suppressed(session, reply.sender_email):
                    record_status_transition(
                        session,
                        reply,
                        to_status="SEND_BLOCKED_SUPPRESSED",
                        note="Blocked manual_email: sender is on active suppression list.",
                    )
                    session.commit()
                    return {"triage_next": "end", "current_status": "SEND_BLOCKED_SUPPRESSED"}

                draft = ReplyDraft(
                    reply_id=reply.id,
                    draft_body=body,
                    edited_body=body,
                    source_kb_ids=[],
                    unanswered_questions=[],
                    approved_by=approved_by,
                    approved_at=_utcnow(),
                )
                session.add(draft)
                session.flush()
                record_status_transition(
                    session,
                    reply,
                    to_status="APPROVED",
                    note=f"Human triage: manual email written and approved by {approved_by}",
                )
                session.commit()
                return {
                    "triage_next": "finalize_send",
                    "draft_id": draft.id,
                    "draft_body": body,
                    "current_status": "APPROVED",
                }

            if action == "reclassify":
                new_label_raw = decision.get("new_label")
                new_label = Label(str(new_label_raw))  # validates against exact 5 labels
                reply.classification = new_label.value
                reply.decided_by = "human"
                reply.off_topic = bool(decision.get("off_topic", False))
                new_follow_up = decision.get("follow_up_after")
                if new_follow_up:
                    parsed_fu = date.fromisoformat(str(new_follow_up))
                    reply.follow_up_after = parsed_fu
                    follow_up_iso = parsed_fu.isoformat()
                else:
                    reply.follow_up_after = None
                    follow_up_iso = None
                record_status_transition(
                    session,
                    reply,
                    to_status="RECLASSIFIED",
                    note=f"Human triage: reclassified to {new_label.value}",
                )
                session.commit()
                return {
                    "triage_next": "route",
                    "classification": new_label.value,
                    "decided_by": "human",
                    "off_topic": reply.off_topic,
                    "follow_up_after": follow_up_iso,
                    "current_status": "RECLASSIFIED",
                }

            raise ValueError(
                f"Unknown human_triage action '{action}'. "
                "Expected one of: suppress, snooze, manual_email, reclassify."
            )

    def after_human_triage(
        state: ReplyState,
    ) -> Literal["schedule_followup", "finalize_send", "route", "__end__"]:
        nxt = state.get("triage_next")
        if nxt == "schedule_followup":
            return "schedule_followup"
        if nxt == "finalize_send":
            return "finalize_send"
        if nxt == "route":
            return "route"
        return END

    # 8. CHECK_KB: enforce hard rule — zero active+approved KB entries blocks drafting
    def check_kb(state: ReplyState) -> dict[str, Any]:
        with session_factory() as session:
            entries = (
                session.execute(
                    select(KBEntry)
                    .where(
                        KBEntry.active.is_(True),
                        KBEntry.review_status == "approved",
                    )
                    .order_by(KBEntry.id.asc())
                )
                .scalars()
                .all()
            )
            kb_list = [
                {
                    "id": e.id,
                    "title": e.title,
                    "content": e.content,
                    "category": e.category,
                }
                for e in entries
            ]

            if not kb_list:
                reply = session.get(InboundReply, state["reply_id"])
                assert reply is not None
                record_status_transition(
                    session,
                    reply,
                    to_status="DRAFT_BLOCKED_NO_KB",
                    note="Zero active, approved KB entries; draft blocked and LLM not called.",
                )
                session.commit()
                return {
                    "approved_kb_entries": [],
                    "current_status": "DRAFT_BLOCKED_NO_KB",
                }

        return {"approved_kb_entries": kb_list}

    def after_check_kb(state: ReplyState) -> Literal["draft_reply", "__end__"]:
        return "draft_reply" if state.get("approved_kb_entries") else END

    # 9. DRAFT_REPLY: KB-grounded LLM draft + code guardrails
    def draft_reply(state: ReplyState) -> dict[str, Any]:
        # Hard-rule guard: only Interested / Needs More Info ever get a draft
        label = state.get("classification")
        if label not in {Label.INTERESTED.value, Label.NEEDS_MORE_INFO.value}:
            raise RuntimeError(f"Hard rule violation: cannot draft reply for label '{label}'.")

        kb_entries = state.get("approved_kb_entries") or []
        if not kb_entries:
            raise RuntimeError("Hard rule violation: cannot draft reply with zero approved KB entries.")

        active_draft_client = draft_llm_client if draft_llm_client is not None else llm_client
        use_mock = mock_llm if active_draft_client is None else active_draft_client.mock

        outcome = generate_draft(
            subject=state.get("subject") or "",
            raw_body=state.get("raw_body") or "",
            classification=label,
            kb_entries=kb_entries,
            extraction=state.get("extracted_json"),
            llm_client=active_draft_client,
            mock=use_mock,
            settings=active_settings,
        )

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            assert reply is not None
            draft = ReplyDraft(
                reply_id=reply.id,
                draft_body=outcome.draft.draft_body,
                source_kb_ids=outcome.draft.source_kb_ids,
                unanswered_questions=outcome.draft.unanswered_questions,
            )
            session.add(draft)
            session.flush()
            warn_suffix = (
                f" | guardrail_warnings={len(outcome.guardrail_warnings)}"
                if outcome.guardrail_warnings
                else ""
            )
            record_status_transition(
                session,
                reply,
                to_status="AWAITING_APPROVAL",
                note=(
                    f"Draft id={draft.id} generated ({outcome.model_used}, "
                    f"KB ids={outcome.draft.source_kb_ids}){warn_suffix}; awaiting human review."
                ),
            )
            session.commit()
            draft_id = draft.id

        return {
            "draft_id": draft_id,
            "draft_body": outcome.draft.draft_body,
            "source_kb_ids": outcome.draft.source_kb_ids,
            "unanswered_questions": outcome.draft.unanswered_questions,
            "guardrail_warnings": outcome.guardrail_warnings,
            "current_status": "AWAITING_APPROVAL",
        }

    # 10. HUMAN_REVIEW (interrupt): small, re-runnable pause node for draft approval
    def human_review(state: ReplyState) -> dict[str, Any]:
        # Pure payload construction BEFORE interrupt() -> 100% safe to re-run on resume!
        payload = {
            "type": "human_review",
            "reply_id": state["reply_id"],
            "draft_id": state.get("draft_id"),
            "sender_email": state["sender_email"],
            "subject": state.get("subject"),
            "classification": state.get("classification"),
            "draft_body": state.get("draft_body"),
            "source_kb_ids": state.get("source_kb_ids", []),
            "unanswered_questions": state.get("unanswered_questions", []),
            "guardrail_warnings": state.get("guardrail_warnings", []),
            "contact_email_in_body": state.get("contact_email_in_body"),
            "email_mismatch": state.get("email_mismatch", False),
            "allowed_actions": ["approve", "edit_and_approve", "reject"],
        }

        decision: dict[str, Any] = interrupt(payload)
        action = str(decision.get("action", "")).strip().lower()

        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            draft = session.get(ReplyDraft, state["draft_id"])
            assert reply is not None and draft is not None

            if action == "approve":
                approved_by = str(decision.get("approved_by") or "").strip()
                if not approved_by:
                    raise ValueError("approve action requires 'approved_by'.")
                draft.approved_by = approved_by
                draft.approved_at = _utcnow()
                record_status_transition(
                    session,
                    reply,
                    to_status="APPROVED",
                    note=f"Draft id={draft.id} approved by {approved_by}",
                )
                session.commit()
                return {"review_next": "finalize_send", "current_status": "APPROVED"}

            if action == "edit_and_approve":
                approved_by = str(decision.get("approved_by") or "").strip()
                edited_body = str(decision.get("edited_body") or "").strip()
                if not approved_by:
                    raise ValueError("edit_and_approve action requires 'approved_by'.")
                if not edited_body:
                    raise ValueError("edit_and_approve action requires non-empty 'edited_body'.")
                draft.edited_body = edited_body
                draft.approved_by = approved_by
                draft.approved_at = _utcnow()
                record_status_transition(
                    session,
                    reply,
                    to_status="APPROVED",
                    note=f"Draft id={draft.id} edited and approved by {approved_by}",
                )
                session.commit()
                return {
                    "review_next": "finalize_send",
                    "draft_body": edited_body,
                    "current_status": "APPROVED",
                }

            if action == "reject":
                note = str(decision.get("note") or "Draft rejected by human reviewer")
                record_status_transition(
                    session,
                    reply,
                    to_status="REJECTED",
                    note=f"Draft id={draft.id} rejected: {note}",
                )
                session.commit()
                return {"review_next": "end", "current_status": "REJECTED"}

            raise ValueError(
                f"Unknown human_review action '{action}'. "
                "Expected one of: approve, edit_and_approve, reject."
            )

    def after_human_review(state: ReplyState) -> Literal["finalize_send", "__end__"]:
        return "finalize_send" if state.get("review_next") == "finalize_send" else END

    # 11. FINALIZE_SEND: calls the shared send_approved_reply() (guard + simulated/SMTP)
    def finalize_send(state: ReplyState) -> dict[str, Any]:
        with session_factory() as session:
            reply = session.get(InboundReply, state["reply_id"])
            draft = session.get(ReplyDraft, state["draft_id"])
            assert reply is not None and draft is not None

            outcome = send_approved_reply(
                session=session,
                reply=reply,
                draft=draft,
                settings=active_settings,
                smtp_factory=smtp_factory,
            )

        return {"current_status": outcome.status}

    # Assemble StateGraph
    builder = StateGraph(ReplyState)

    builder.add_node("ingest", ingest)
    builder.add_node("rule_triage", rule_triage)
    builder.add_node("llm_classify", llm_classify)
    builder.add_node("route", route)
    builder.add_node("suppress_now", suppress_now)
    builder.add_node("schedule_followup", schedule_followup)
    builder.add_node("human_triage", human_triage)
    builder.add_node("check_kb", check_kb)
    builder.add_node("draft_reply", draft_reply)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize_send", finalize_send)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "rule_triage")
    builder.add_conditional_edges(
        "rule_triage",
        after_rule_triage,
        {"route": "route", "llm_classify": "llm_classify"},
    )
    builder.add_edge("llm_classify", "route")
    builder.add_conditional_edges(
        "route",
        route_selector,
        {
            "suppress_now": "suppress_now",
            "schedule_followup": "schedule_followup",
            "human_triage": "human_triage",
            "check_kb": "check_kb",
        },
    )
    builder.add_edge("suppress_now", END)
    builder.add_edge("schedule_followup", END)
    builder.add_conditional_edges(
        "human_triage",
        after_human_triage,
        {
            "schedule_followup": "schedule_followup",
            "finalize_send": "finalize_send",
            "route": "route",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "check_kb",
        after_check_kb,
        {"draft_reply": "draft_reply", END: END},
    )
    builder.add_edge("draft_reply", "human_review")
    builder.add_conditional_edges(
        "human_review",
        after_human_review,
        {"finalize_send": "finalize_send", END: END},
    )
    builder.add_edge("finalize_send", END)

    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Convenience Run & Resume Helpers (enforcing thread_id = str(reply_id))
# ---------------------------------------------------------------------------


def thread_config(reply_id: int) -> dict[str, Any]:
    """Return the LangGraph RunnableConfig binding thread_id to the inbound reply ID."""
    return {"configurable": {"thread_id": str(reply_id)}}


def start_workflow(
    graph: Any,
    reply_id: int,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Start the workflow for an already-created InboundReply using thread_id=str(reply_id)."""
    initial_state: ReplyState = {"reply_id": reply_id}
    if headers:
        initial_state["headers"] = headers
    return graph.invoke(initial_state, config=thread_config(reply_id))


def resume_workflow(
    graph: Any,
    reply_id: int,
    resume_payload: dict[str, Any],
) -> dict[str, Any]:
    """Resume a paused interrupt() node on the same thread_id using Command(resume=...)."""
    return graph.invoke(Command(resume=resume_payload), config=thread_config(reply_id))


def trigger_draft_from_kb(
    graph: Any,
    reply: InboundReply,
) -> dict[str, Any]:
    """Continue a previously KB-blocked reply from check_kb -> draft_reply -> human_review.

    Uses update_state(..., as_node='route') on thread_id=str(reply.id) so classification
    is NOT re-executed and the resulting human_review interrupt lives on the exact same thread.
    """
    cfg = thread_config(reply.id)
    cleaned_body = strip_quoted_and_signature(reply.raw_body)
    body_emails = extract_body_emails(cleaned_body)
    contact_email, mismatch = select_contact_email(body_emails, reply.sender_email)

    graph.update_state(
        cfg,
        {
            "reply_id": reply.id,
            "sender_email": reply.sender_email,
            "reply_to": reply.reply_to,
            "subject": reply.subject,
            "raw_body": reply.raw_body,
            "body_emails_found": body_emails,
            "contact_email_in_body": contact_email,
            "email_mismatch": mismatch,
            "classification": reply.classification,
            "decided_by": reply.decided_by,
            "extracted_json": reply.extracted_json,
            "off_topic": reply.off_topic,
            "already_suppressed": False,
            "route_target": "check_kb",
        },
        as_node="route",
    )
    return graph.invoke(None, config=cfg)

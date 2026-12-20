"""FastAPI application and endpoints for ReplyPilot (app/api/main.py).

Run locally:
    .venv\\Scripts\\python.exe -m uvicorn app.api.main:app --reload
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date
import imaplib
from pathlib import Path
import smtplib
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.classify import extract_body_emails, select_contact_email
from app.agent.draft import check_draft_guardrails
from app.agent.graph import (
    build_graph,
    create_inbound_reply,
    is_actively_suppressed,
    managed_checkpointer,
    record_status_transition,
    resume_workflow,
    start_workflow,
    thread_config,
    trigger_draft_from_kb,
)
from app.agent.llm import LLMClient
from app.agent.rules import strip_quoted_and_signature
from app.api.schemas import (
    DraftResponse,
    IngestReplyRequest,
    KBEntryCreateRequest,
    KBEntryResponse,
    KBEntryUpdateRequest,
    KBImportRequest,
    KBImportResponse,
    MailFetchResponse,
    ReplyDetailResponse,
    ReplySummaryResponse,
    ReviewActionRequest,
    SourceTagItem,
    StatusHistoryItem,
    SuppressionEntryResponse,
    TriageActionRequest,
)
from app.config import Settings, get_settings
from app.db.models import InboundReply, KBEntry, ReplyDraft, StatusHistory, SuppressionEntry
from app.db.session import SessionLocal, init_db
from app.kb_import import (
    KBImportError,
    compute_content_hash,
    import_kb_from_source,
)
from app.mail.imap_client import IMAPFetchError, fetch_and_ingest_unseen
from app.schemas import Label


# ---------------------------------------------------------------------------
# Helpers to inspect live LangGraph interrupt state & build response objects
# ---------------------------------------------------------------------------


def _get_interrupt_info(graph: Any, reply_id: int) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Read the current LangGraph checkpoint for thread_id=str(reply_id) to see if paused."""
    try:
        snapshot = graph.get_state(thread_config(reply_id))
    except Exception:
        return False, None, None

    if snapshot is None or not getattr(snapshot, "tasks", None):
        return False, None, None

    for task in snapshot.tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            payload = interrupts[0].value
            if isinstance(payload, dict):
                return True, str(payload.get("type") or ""), payload
            return True, None, {"value": payload}
    return False, None, None


def _build_reply_detail(
    session: Session,
    graph: Any,
    reply: InboundReply,
) -> ReplyDetailResponse:
    """Assemble full ReplyDetailResponse with regex body emails, mismatch, draft, tags & audit trail."""
    cleaned = strip_quoted_and_signature(reply.raw_body)
    body_emails = extract_body_emails(cleaned)
    contact_email, mismatch = select_contact_email(body_emails, reply.sender_email)
    # Prefer stored contact_email_in_body if already populated
    effective_contact = reply.contact_email_in_body or contact_email

    # Latest draft (if any)
    latest_draft = (
        session.execute(
            select(ReplyDraft)
            .where(ReplyDraft.reply_id == reply.id)
            .order_by(ReplyDraft.id.desc())
            .limit(1)
        )
        .scalars()
        .first()
    )

    source_tags: list[SourceTagItem] = []
    draft_resp: DraftResponse | None = None

    if latest_draft is not None:
        kb_ids = [int(i) for i in (latest_draft.source_kb_ids or [])]
        if kb_ids:
            kb_rows = (
                session.execute(select(KBEntry).where(KBEntry.id.in_(kb_ids))).scalars().all()
            )
            kb_by_id = {row.id: row for row in kb_rows}
            for kb_id in kb_ids:
                if kb_id in kb_by_id:
                    row = kb_by_id[kb_id]
                    source_tags.append(
                        SourceTagItem(
                            id=row.id,
                            title=row.title,
                            category=row.category,
                            section_anchor=row.section_anchor,
                        )
                    )

        # Compute live guardrail warnings against active, approved KB entries
        approved_kb = (
            session.execute(
                select(KBEntry).where(
                    KBEntry.active.is_(True),
                    KBEntry.review_status == "approved",
                )
            )
            .scalars()
            .all()
        )
        kb_dicts = [{"id": e.id, "title": e.title, "content": e.content} for e in approved_kb]
        body_to_check = latest_draft.edited_body or latest_draft.draft_body
        warnings = check_draft_guardrails(body_to_check, kb_dicts)

        draft_resp = DraftResponse(
            id=latest_draft.id,
            reply_id=latest_draft.reply_id,
            draft_body=latest_draft.draft_body,
            edited_body=latest_draft.edited_body,
            source_kb_ids=kb_ids,
            unanswered_questions=list(latest_draft.unanswered_questions or []),
            approved_by=latest_draft.approved_by,
            approved_at=latest_draft.approved_at,
            sent_at=latest_draft.sent_at,
            send_error=latest_draft.send_error,
            guardrail_warnings=warnings,
        )

    history_rows = (
        session.execute(
            select(StatusHistory)
            .where(StatusHistory.reply_id == reply.id)
            .order_by(StatusHistory.id.asc())
        )
        .scalars()
        .all()
    )
    history_items = [
        StatusHistoryItem(
            id=h.id,
            from_status=h.from_status,
            to_status=h.to_status,
            note=h.note,
            timestamp=h.timestamp,
        )
        for h in history_rows
    ]

    paused, interrupt_type, interrupt_payload = _get_interrupt_info(graph, reply.id)

    return ReplyDetailResponse(
        id=reply.id,
        sender_email=reply.sender_email,
        reply_to=reply.reply_to,
        subject=reply.subject,
        raw_body=reply.raw_body,
        message_id=reply.message_id,
        in_reply_to=reply.in_reply_to,
        source=reply.source,
        classification=reply.classification,
        decided_by=reply.decided_by,
        extracted_json=reply.extracted_json,
        body_emails=body_emails,
        contact_email_in_body=effective_contact,
        email_mismatch=mismatch,
        off_topic=reply.off_topic,
        follow_up_after=reply.follow_up_after,
        current_status=reply.current_status,
        created_at=reply.created_at,
        draft=draft_resp,
        source_tags=source_tags,
        status_history=history_items,
        paused=paused,
        interrupt_type=interrupt_type,
        interrupt_payload=interrupt_payload,
    )


def _kb_to_response(entry: KBEntry) -> KBEntryResponse:
    return KBEntryResponse(
        id=entry.id,
        title=entry.title,
        content=entry.content,
        category=entry.category,
        source=entry.source,
        section_anchor=entry.section_anchor,
        content_hash=entry.content_hash,
        imported_at=entry.imported_at,
        review_status=entry.review_status,
        active=entry.active,
        updated_at=entry.updated_at,
    )


def _suppression_to_response(entry: SuppressionEntry) -> SuppressionEntryResponse:
    return SuppressionEntryResponse(
        id=entry.id,
        email=entry.email,
        type=entry.type,
        reason=entry.reason,
        source=entry.source,
        active=entry.active,
        created_at=entry.created_at,
    )


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    session_factory: sessionmaker[Session] | None = None,
    settings: Settings | None = None,
    sqlite_checkpoint_path: str | Path | None = None,
    llm_client: LLMClient | None = None,
    draft_llm_client: LLMClient | None = None,
    mock_llm: bool = False,
    today_fn: Callable[[], date] = date.today,
    auto_init_db: bool = True,
    imap_factory: Callable[[str, int], Any] = imaplib.IMAP4_SSL,
    smtp_factory: Callable[..., Any] = smtplib.SMTP_SSL,
) -> FastAPI:
    """Create a configured FastAPI app (supports isolated DB/checkpointer/mock LLM for tests)."""
    active_settings = settings or get_settings()
    active_session_factory = session_factory or SessionLocal

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if auto_init_db and session_factory is None:
            init_db()
        with managed_checkpointer(
            settings=active_settings,
            sqlite_path=sqlite_checkpoint_path,
        ) as checkpointer:
            app.state.settings = active_settings
            app.state.session_factory = active_session_factory
            app.state.graph = build_graph(
                checkpointer=checkpointer,
                session_factory=active_session_factory,
                llm_client=llm_client,
                draft_llm_client=draft_llm_client,
                mock_llm=mock_llm,
                today_fn=today_fn,
                settings=active_settings,
                smtp_factory=smtp_factory,
            )
            app.state.imap_factory = imap_factory
            yield

    app = FastAPI(
        title="ReplyPilot API",
        description="Inbound-email triage, KB-grounded drafting, and human-in-the-loop approval API for AI Services.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_session(request: Request):
        db = request.app.state.session_factory()
        try:
            yield db
        finally:
            db.close()

    # -----------------------------------------------------------------------
    # Health
    # -----------------------------------------------------------------------

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        cfg: Settings = request.app.state.settings
        return {
            "status": "ok",
            "database": "postgres" if cfg.is_postgres else "sqlite",
            "send_mode": cfg.send_mode,
            "demo_mode": cfg.demo_mode,
            "model": "mock" if mock_llm else cfg.groq_model,
        }

    # -----------------------------------------------------------------------
    # Gmail IMAP Fetch Endpoint
    # -----------------------------------------------------------------------

    @app.post("/mail/fetch", response_model=MailFetchResponse)
    def fetch_gmail(request: Request) -> MailFetchResponse:
        """Poll Gmail INBOX via IMAP for UNSEEN messages and run each through LangGraph."""
        try:
            res = fetch_and_ingest_unseen(
                session_factory=request.app.state.session_factory,
                graph=request.app.state.graph,
                settings=request.app.state.settings,
                imap_factory=request.app.state.imap_factory,
            )
        except IMAPFetchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return MailFetchResponse(
            new=res.new,
            skipped=res.skipped,
            ignored=res.ignored,
            ingested_reply_ids=res.ingested_reply_ids,
            errors=res.errors,
        )

    # -----------------------------------------------------------------------
    # Replies Endpoints
    # -----------------------------------------------------------------------

    @app.post(
        "/replies/ingest",
        response_model=ReplyDetailResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def ingest_reply(
        payload: IngestReplyRequest,
        request: Request,
        db: Session = Depends(get_session),
    ) -> ReplyDetailResponse:
        # Prevent duplicate ingestion when RFC Message-ID is provided
        if payload.message_id:
            existing = db.execute(
                select(InboundReply).where(InboundReply.message_id == payload.message_id)
            ).scalar_one_or_none()
            if existing is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Duplicate message_id already ingested as reply id={existing.id}.",
                )

        reply = create_inbound_reply(
            session=db,
            sender_email=str(payload.sender_email),
            reply_to=str(payload.reply_to) if payload.reply_to else None,
            subject=payload.subject,
            raw_body=payload.raw_body,
            message_id=payload.message_id,
            in_reply_to=payload.in_reply_to,
            source=payload.source,
        )

        graph = request.app.state.graph
        start_workflow(graph, reply.id, headers=payload.headers or None)

        db.expire_all()
        refreshed = db.get(InboundReply, reply.id)
        assert refreshed is not None
        return _build_reply_detail(db, graph, refreshed)

    @app.get("/replies", response_model=list[ReplySummaryResponse])
    def list_replies(
        status_filter: str | None = Query(default=None, alias="status"),
        classification: str | None = Query(default=None),
        db: Session = Depends(get_session),
    ) -> list[ReplySummaryResponse]:
        stmt = select(InboundReply).order_by(InboundReply.id.desc())
        if status_filter:
            stmt = stmt.where(InboundReply.current_status == status_filter)
        if classification:
            stmt = stmt.where(InboundReply.classification == classification)
        rows = db.execute(stmt).scalars().all()
        return [
            ReplySummaryResponse(
                id=r.id,
                sender_email=r.sender_email,
                reply_to=r.reply_to,
                subject=r.subject,
                source=r.source,
                classification=r.classification,
                decided_by=r.decided_by,
                off_topic=r.off_topic,
                follow_up_after=r.follow_up_after,
                current_status=r.current_status,
                created_at=r.created_at,
            )
            for r in rows
        ]

    @app.get("/replies/{reply_id}", response_model=ReplyDetailResponse)
    def get_reply_detail(
        reply_id: int,
        request: Request,
        db: Session = Depends(get_session),
    ) -> ReplyDetailResponse:
        reply = db.get(InboundReply, reply_id)
        if reply is None:
            raise HTTPException(status_code=404, detail=f"Reply id={reply_id} not found.")
        return _build_reply_detail(db, request.app.state.graph, reply)

    @app.post("/replies/{reply_id}/review", response_model=ReplyDetailResponse)
    def review_reply(
        reply_id: int,
        payload: ReviewActionRequest,
        request: Request,
        db: Session = Depends(get_session),
    ) -> ReplyDetailResponse:
        reply = db.get(InboundReply, reply_id)
        if reply is None:
            raise HTTPException(status_code=404, detail=f"Reply id={reply_id} not found.")

        graph = request.app.state.graph
        paused, interrupt_type, _ = _get_interrupt_info(graph, reply_id)
        if not paused or interrupt_type != "human_review":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Reply id={reply_id} is not paused at human_review "
                    f"(current_status={reply.current_status})."
                ),
            )

        resume_data: dict[str, Any] = {"action": payload.action}
        if payload.approved_by:
            resume_data["approved_by"] = payload.approved_by.strip()
        if payload.edited_body:
            resume_data["edited_body"] = payload.edited_body.strip()
        if payload.note:
            resume_data["note"] = payload.note.strip()

        resume_workflow(graph, reply_id, resume_data)
        db.expire_all()
        refreshed = db.get(InboundReply, reply_id)
        assert refreshed is not None
        return _build_reply_detail(db, graph, refreshed)

    @app.post("/replies/{reply_id}/triage", response_model=ReplyDetailResponse)
    def triage_reply(
        reply_id: int,
        payload: TriageActionRequest,
        request: Request,
        db: Session = Depends(get_session),
    ) -> ReplyDetailResponse:
        reply = db.get(InboundReply, reply_id)
        if reply is None:
            raise HTTPException(status_code=404, detail=f"Reply id={reply_id} not found.")

        graph = request.app.state.graph
        paused, interrupt_type, _ = _get_interrupt_info(graph, reply_id)
        if not paused or interrupt_type != "human_triage":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Reply id={reply_id} is not paused at human_triage "
                    f"(current_status={reply.current_status})."
                ),
            )

        resume_data: dict[str, Any] = {"action": payload.action}
        if payload.reason:
            resume_data["reason"] = payload.reason.strip()
        if payload.suppression_type:
            resume_data["suppression_type"] = payload.suppression_type
        if payload.follow_up_after is not None:
            resume_data["follow_up_after"] = payload.follow_up_after.isoformat()
        if payload.body:
            resume_data["body"] = payload.body.strip()
        if payload.approved_by:
            resume_data["approved_by"] = payload.approved_by.strip()
        if payload.new_label is not None:
            resume_data["new_label"] = payload.new_label.value
        resume_data["off_topic"] = payload.off_topic
        if payload.note:
            resume_data["note"] = payload.note.strip()

        resume_workflow(graph, reply_id, resume_data)
        db.expire_all()
        refreshed = db.get(InboundReply, reply_id)
        assert refreshed is not None
        return _build_reply_detail(db, graph, refreshed)

    @app.post("/replies/{reply_id}/generate-draft", response_model=ReplyDetailResponse)
    def generate_draft_for_reply(
        reply_id: int,
        request: Request,
        db: Session = Depends(get_session),
    ) -> ReplyDetailResponse:
        reply = db.get(InboundReply, reply_id)
        if reply is None:
            raise HTTPException(status_code=404, detail=f"Reply id={reply_id} not found.")

        # Hard rule: only Interested / Needs More Info ever get a draft
        if reply.classification not in {Label.INTERESTED.value, Label.NEEDS_MORE_INFO.value}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Cannot generate draft for classification '{reply.classification}'. "
                    "Only 'Interested' and 'Needs More Info' replies may receive drafts."
                ),
            )

        if reply.off_topic:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot generate draft for an off_topic reply.",
            )

        if is_actively_suppressed(db, reply.sender_email):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot generate draft: sender is on the active suppression list.",
            )

        approved_count = (
            db.execute(
                select(KBEntry.id).where(
                    KBEntry.active.is_(True),
                    KBEntry.review_status == "approved",
                )
            )
            .scalars()
            .first()
        )
        if approved_count is None:
            if reply.current_status != "DRAFT_BLOCKED_NO_KB":
                record_status_transition(
                    db,
                    reply,
                    to_status="DRAFT_BLOCKED_NO_KB",
                    note="Manual generate-draft blocked: zero active, approved KB entries.",
                )
                db.commit()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot generate draft: zero active, approved KB entries (DRAFT_BLOCKED_NO_KB).",
            )

        graph = request.app.state.graph
        trigger_draft_from_kb(graph, reply)
        db.expire_all()
        refreshed = db.get(InboundReply, reply_id)
        assert refreshed is not None
        return _build_reply_detail(db, graph, refreshed)

    # -----------------------------------------------------------------------
    # Suppression Endpoints
    # -----------------------------------------------------------------------

    @app.get("/suppression", response_model=list[SuppressionEntryResponse])
    def list_suppression(
        active_only: bool = Query(default=False),
        db: Session = Depends(get_session),
    ) -> list[SuppressionEntryResponse]:
        stmt = select(SuppressionEntry).order_by(SuppressionEntry.id.desc())
        if active_only:
            stmt = stmt.where(SuppressionEntry.active.is_(True))
        rows = db.execute(stmt).scalars().all()
        return [_suppression_to_response(r) for r in rows]

    @app.post("/suppression/{suppression_id}/undo", response_model=SuppressionEntryResponse)
    def undo_suppression(
        suppression_id: int,
        db: Session = Depends(get_session),
    ) -> SuppressionEntryResponse:
        entry = db.get(SuppressionEntry, suppression_id)
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"Suppression entry id={suppression_id} not found."
            )

        entry.active = False
        # Record audit note on the latest reply from this email if present
        latest_reply = (
            db.execute(
                select(InboundReply)
                .where(InboundReply.sender_email == entry.email)
                .order_by(InboundReply.id.desc())
                .limit(1)
            )
            .scalars()
            .first()
        )
        if latest_reply is not None:
            db.add(
                StatusHistory(
                    reply_id=latest_reply.id,
                    from_status=latest_reply.current_status,
                    to_status=latest_reply.current_status,
                    note=f"Human undid suppression entry id={entry.id} for {entry.email}",
                )
            )
        db.commit()
        db.refresh(entry)
        return _suppression_to_response(entry)

    # -----------------------------------------------------------------------
    # Knowledge Base Endpoints
    # -----------------------------------------------------------------------

    @app.get("/kb", response_model=list[KBEntryResponse])
    def list_kb(
        review_status: str | None = Query(default=None),
        active: bool | None = Query(default=None),
        db: Session = Depends(get_session),
    ) -> list[KBEntryResponse]:
        stmt = select(KBEntry).order_by(KBEntry.id.asc())
        if review_status is not None:
            stmt = stmt.where(KBEntry.review_status == review_status)
        if active is not None:
            stmt = stmt.where(KBEntry.active.is_(active))
        rows = db.execute(stmt).scalars().all()
        return [_kb_to_response(r) for r in rows]

    @app.post("/kb", response_model=KBEntryResponse, status_code=status.HTTP_201_CREATED)
    def create_kb_entry(
        payload: KBEntryCreateRequest,
        db: Session = Depends(get_session),
    ) -> KBEntryResponse:
        entry = KBEntry(
            title=payload.title.strip(),
            content=payload.content.strip(),
            category=payload.category.strip() if payload.category else "manual",
            source=payload.source.strip(),
            section_anchor=payload.section_anchor,
            content_hash=compute_content_hash(payload.title, payload.content),
            review_status="pending_review",
            active=False,
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)
        return _kb_to_response(entry)

    @app.put("/kb/{kb_id}", response_model=KBEntryResponse)
    def update_kb_entry(
        kb_id: int,
        payload: KBEntryUpdateRequest,
        db: Session = Depends(get_session),
    ) -> KBEntryResponse:
        entry = db.get(KBEntry, kb_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"KB entry id={kb_id} not found.")

        if payload.title is not None:
            entry.title = payload.title.strip()
        if payload.content is not None:
            entry.content = payload.content.strip()
        if payload.category is not None:
            entry.category = payload.category.strip()
        if payload.active is not None:
            entry.active = payload.active

        entry.content_hash = compute_content_hash(entry.title, entry.content)
        db.commit()
        db.refresh(entry)
        return _kb_to_response(entry)

    @app.delete("/kb/{kb_id}", response_model=KBEntryResponse)
    def soft_delete_kb_entry(
        kb_id: int,
        db: Session = Depends(get_session),
    ) -> KBEntryResponse:
        """Soft delete: marks active=False without removing the row from the database."""
        entry = db.get(KBEntry, kb_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"KB entry id={kb_id} not found.")

        entry.active = False
        db.commit()
        db.refresh(entry)
        return _kb_to_response(entry)

    @app.post("/kb/import", response_model=KBImportResponse)
    def import_kb(
        request: Request,
        payload: KBImportRequest | None = None,
        db: Session = Depends(get_session),
    ) -> KBImportResponse:
        cfg: Settings = request.app.state.settings
        source_override = payload.source if payload else None
        try:
            summary = import_kb_from_source(
                session=db,
                source=source_override,
                settings=cfg,
            )
        except (FileNotFoundError, KBImportError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return KBImportResponse(
            source=summary.source,
            added=summary.added,
            updated=summary.updated,
            pending_revisions_for_approved=summary.pending_revisions_for_approved,
            skipped=summary.skipped,
            flagged_missing=summary.flagged_missing,
        )

    @app.post("/kb/{kb_id}/approve", response_model=KBEntryResponse)
    def approve_kb_entry(
        kb_id: int,
        db: Session = Depends(get_session),
    ) -> KBEntryResponse:
        entry = db.get(KBEntry, kb_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"KB entry id={kb_id} not found.")
        entry.review_status = "approved"
        entry.active = True
        db.commit()
        db.refresh(entry)
        return _kb_to_response(entry)

    @app.post("/kb/{kb_id}/reject", response_model=KBEntryResponse)
    def reject_kb_entry(
        kb_id: int,
        db: Session = Depends(get_session),
    ) -> KBEntryResponse:
        entry = db.get(KBEntry, kb_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"KB entry id={kb_id} not found.")
        entry.review_status = "rejected"
        entry.active = False
        db.commit()
        db.refresh(entry)
        return _kb_to_response(entry)

    return app


# Default ASGI app instance for: uvicorn app.api.main:app --reload
app = create_app()

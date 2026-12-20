"""API and send-guard tests for Step 7 (isolated SQLite test DB + mock LLM)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.main import create_app
from app.config import Settings
from app.db.models import Base, InboundReply, ReplyDraft
from app.mail.send_guard import check_send_guard


FIXED_TODAY = date(2026, 12, 18)


def make_test_client(
    tmp_path: Path,
    demo_mode: bool = False,
    allowed_recipients: str = "",
):
    """Build an isolated TestClient backed by a fresh SQLite DB, SqliteSaver, and mock LLM."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    settings = Settings(
        database_url="",
        groq_api_key="",
        send_mode="simulated",
        demo_mode=demo_mode,
        allowed_recipients=allowed_recipients,
        kb_source="data/sample_company_site.html",
    )
    app = create_app(
        session_factory=TestSessionLocal,
        settings=settings,
        sqlite_checkpoint_path=tmp_path / "api_checkpoints.sqlite",
        mock_llm=True,
        today_fn=lambda: FIXED_TODAY,
        auto_init_db=False,
    )
    return app, TestSessionLocal


# ---------------------------------------------------------------------------
# 1. Health & Pydantic input validation
# ---------------------------------------------------------------------------


def test_health_and_pydantic_input_validation(tmp_path: Path) -> None:
    app, _ = make_test_client(tmp_path)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # Invalid sender email rejected (422)
        bad_email = client.post(
            "/replies/ingest",
            json={"sender_email": "not-an-email", "raw_body": "Hi"},
        )
        assert bad_email.status_code == 422

        # Unknown extra field rejected (422)
        bad_extra = client.post(
            "/replies/ingest",
            json={
                "sender_email": "ok@example.com",
                "raw_body": "Hi",
                "unexpected": 123,
            },
        )
        assert bad_extra.status_code == 422

        # Review missing approved_by rejected (422)
        bad_rev = client.post("/replies/1/review", json={"action": "approve"})
        assert bad_rev.status_code == 422

        # Triage snooze missing follow_up_after rejected (422)
        bad_tri = client.post("/replies/1/triage", json={"action": "snooze"})
        assert bad_tri.status_code == 422


# ---------------------------------------------------------------------------
# 2. KB CRUD, Import, Approve, Reject & Soft Delete
# ---------------------------------------------------------------------------


def test_kb_import_crud_approve_reject_and_soft_delete(tmp_path: Path) -> None:
    app, _ = make_test_client(tmp_path)
    with TestClient(app) as client:
        # Import from sample_company_site.html
        imp = client.post("/kb/import", json={})
        assert imp.status_code == 200
        imp_data = imp.json()
        assert len(imp_data["added"]) >= 10

        # Create manual KB entry (starts pending_review + active=False)
        created = client.post(
            "/kb",
            json={
                "title": "Security Overview",
                "content": "AI Services follows strict data isolation practices.",
                "category": "security",
            },
        )
        assert created.status_code == 201
        kb_id = created.json()["id"]
        assert created.json()["review_status"] == "pending_review"
        assert created.json()["active"] is False

        # Edit via PUT
        old_hash = created.json()["content_hash"]
        updated = client.put(
            f"/kb/{kb_id}",
            json={"content": "AI Services enforces strict data isolation and VPC controls."},
        )
        assert updated.status_code == 200
        assert updated.json()["content_hash"] != old_hash

        # Approve -> approved + active=True
        approved = client.post(f"/kb/{kb_id}/approve")
        assert approved.status_code == 200
        assert approved.json()["review_status"] == "approved"
        assert approved.json()["active"] is True

        # Soft delete -> active=False, row still exists in GET /kb
        deleted = client.delete(f"/kb/{kb_id}")
        assert deleted.status_code == 200
        assert deleted.json()["active"] is False
        all_kb = client.get("/kb").json()
        assert any(row["id"] == kb_id and row["active"] is False for row in all_kb)

        # Reject another entry
        other_id = imp_data["added"][0]
        rejected = client.post(f"/kb/{other_id}/reject")
        assert rejected.status_code == 200
        assert rejected.json()["review_status"] == "rejected"
        assert rejected.json()["active"] is False


# ---------------------------------------------------------------------------
# 3. End-to-end Ingest -> KB Blocked -> Generate Draft -> Review -> Send
# ---------------------------------------------------------------------------


def test_ingest_blocked_then_generate_draft_detail_and_review(tmp_path: Path) -> None:
    app, _ = make_test_client(tmp_path)
    with TestClient(app) as client:
        # 1. Ingest Interested email with zero KB -> DRAFT_BLOCKED_NO_KB
        ingest = client.post(
            "/replies/ingest",
            json={
                "sender_email": "nina@cobaltlabs.example.com",
                "subject": "Enquiry: Agentic AI",
                "raw_body": (
                    "Hi AI Services, we are interested in an intro call next week. "
                    "Loop in ops@cobaltlabs.example.com as well."
                ),
                "message_id": "<unique-msg-1@cobaltlabs.example.com>",
                "source": "inbound_enquiry",
            },
        )
        assert ingest.status_code == 201
        data = ingest.json()
        reply_id = data["id"]
        assert data["current_status"] == "DRAFT_BLOCKED_NO_KB"
        assert data["draft"] is None
        assert data["sender_email"] == "nina@cobaltlabs.example.com"
        assert data["body_emails"] == ["ops@cobaltlabs.example.com"]
        assert data["email_mismatch"] is True

        # Duplicate message_id rejected with 409
        dup = client.post(
            "/replies/ingest",
            json={
                "sender_email": "nina@cobaltlabs.example.com",
                "raw_body": "Duplicate",
                "message_id": "<unique-msg-1@cobaltlabs.example.com>",
            },
        )
        assert dup.status_code == 409

        # generate-draft while KB still empty -> 409
        blocked_gen = client.post(f"/replies/{reply_id}/generate-draft")
        assert blocked_gen.status_code == 409

        # 2. Import KB and approve 1 entry
        imp = client.post("/kb/import", json={}).json()
        kb_id = imp["added"][0]
        client.post(f"/kb/{kb_id}/approve")

        # 3. Trigger generate-draft -> pauses at human_review with draft & source_tags!
        gen = client.post(f"/replies/{reply_id}/generate-draft")
        assert gen.status_code == 200
        gen_data = gen.json()
        assert gen_data["current_status"] == "AWAITING_APPROVAL"
        assert gen_data["paused"] is True
        assert gen_data["interrupt_type"] == "human_review"
        assert gen_data["draft"] is not None
        assert len(gen_data["source_tags"]) >= 1
        assert gen_data["source_tags"][0]["id"] == kb_id

        # 4. GET /replies & GET /replies/{id}
        listing = client.get("/replies")
        assert listing.status_code == 200
        assert len(listing.json()) == 1

        detail = client.get(f"/replies/{reply_id}").json()
        assert detail["extracted_json"] is not None
        assert detail["email_mismatch"] is True
        assert len(detail["status_history"]) >= 4

        # 5. Review: edit_and_approve -> SENT
        rev = client.post(
            f"/replies/{reply_id}/review",
            json={
                "action": "edit_and_approve",
                "approved_by": "ops-reviewer",
                "edited_body": "Hi Nina, please share your availability and our team will confirm. — AI Services Team",
            },
        )
        assert rev.status_code == 200
        rev_data = rev.json()
        assert rev_data["current_status"] == "SENT"
        assert rev_data["paused"] is False
        assert rev_data["draft"]["approved_by"] == "ops-reviewer"
        assert rev_data["draft"]["sent_at"] is not None


# ---------------------------------------------------------------------------
# 4. Suppression list & Undo + Human Triage endpoints
# ---------------------------------------------------------------------------


def test_suppression_undo_and_human_triage_endpoints(tmp_path: Path) -> None:
    app, _ = make_test_client(tmp_path)
    with TestClient(app) as client:
        # Unsubscribe -> immediately suppressed
        unsub = client.post(
            "/replies/ingest",
            json={
                "sender_email": "stopme@example.com",
                "raw_body": "Please remove me from your list.",
            },
        )
        assert unsub.status_code == 201
        assert unsub.json()["current_status"] == "SUPPRESSED"

        supps = client.get("/suppression", params={"active_only": True}).json()
        assert len(supps) == 1
        supp_id = supps[0]["id"]
        assert supps[0]["email"] == "stopme@example.com"
        assert supps[0]["type"] == "do_not_contact"

        # Undo suppression
        undone = client.post(f"/suppression/{supp_id}/undo")
        assert undone.status_code == 200
        assert undone.json()["active"] is False
        assert client.get("/suppression", params={"active_only": True}).json() == []

        # Human triage: Not Interested without follow-up -> snooze
        ni = client.post(
            "/replies/ingest",
            json={
                "sender_email": "pass@example.com",
                "raw_body": "No thanks, we built this internally.",
            },
        ).json()
        assert ni["current_status"] == "PENDING_TRIAGE"
        assert ni["paused"] is True
        assert ni["interrupt_type"] == "human_triage"

        snoozed = client.post(
            f"/replies/{ni['id']}/triage",
            json={"action": "snooze", "follow_up_after": "2027-05-01"},
        )
        assert snoozed.status_code == 200
        assert snoozed.json()["current_status"] == "FOLLOW_UP_SCHEDULED"
        assert snoozed.json()["follow_up_after"] == "2027-05-01"


# ---------------------------------------------------------------------------
# 5. Canonical Send Guard tests (approval history, suppression, DEMO_MODE allowlist)
# ---------------------------------------------------------------------------


def test_demo_mode_send_guard_blocks_unlisted_and_allows_listed_recipients(tmp_path: Path) -> None:
    app, _ = make_test_client(
        tmp_path,
        demo_mode=True,
        allowed_recipients="allowed@example.com",
    )
    with TestClient(app) as client:
        kb = client.post(
            "/kb",
            json={"title": "Overview", "content": "AI Services builds agentic AI workflows."},
        ).json()
        client.post(f"/kb/{kb['id']}/approve")

        # 1. Recipient NOT in ALLOWED_RECIPIENTS -> blocked by send guard!
        r_blocked = client.post(
            "/replies/ingest",
            json={"sender_email": "stranger@example.com", "raw_body": "Interested! Call?"},
        ).json()
        res_blocked = client.post(
            f"/replies/{r_blocked['id']}/review",
            json={"action": "approve", "approved_by": "reviewer"},
        ).json()
        assert res_blocked["current_status"] == "SEND_BLOCKED_DEMO_ALLOWLIST"
        assert res_blocked["draft"]["sent_at"] is None
        assert "ALLOWED_RECIPIENTS" in res_blocked["draft"]["send_error"]

        # 2. Recipient IN ALLOWED_RECIPIENTS -> allowed & SENT!
        r_ok = client.post(
            "/replies/ingest",
            json={"sender_email": "allowed@example.com", "raw_body": "Interested! Call?"},
        ).json()
        res_ok = client.post(
            f"/replies/{r_ok['id']}/review",
            json={"action": "approve", "approved_by": "reviewer"},
        ).json()
        assert res_ok["current_status"] == "SENT"
        assert res_ok["draft"]["sent_at"] is not None


def test_send_guard_requires_approved_event_in_status_history(tmp_path: Path) -> None:
    _, TestSessionLocal = make_test_client(tmp_path, demo_mode=False)
    with TestSessionLocal() as session:
        reply = InboundReply(
            sender_email="check@example.com",
            raw_body="Interested",
            current_status="AWAITING_APPROVAL",
        )
        session.add(reply)
        session.flush()
        # Even if draft.approved_by is set directly, missing APPROVED row in status_history must block!
        draft = ReplyDraft(
            reply_id=reply.id,
            draft_body="Hello",
            approved_by="tampered",
            approved_at=datetime.now(timezone.utc),
        )
        session.add(draft)
        session.commit()

        guard = check_send_guard(session, reply, draft, settings=Settings(demo_mode=False))
        assert guard.allowed is False
        assert guard.blocked_status == "SEND_BLOCKED_NO_APPROVAL"

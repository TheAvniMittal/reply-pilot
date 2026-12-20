"""ReplyPilot Neo-Brutalist Streamlit UI (ui/app.py).

Architecture rule:
- This UI calls ONLY the FastAPI HTTP endpoints via httpx.
- It never imports SQLAlchemy, LangGraph, or database models directly.

Run locally (with FastAPI running on http://127.0.0.1:8000):
    .venv\\Scripts\\python.exe -m streamlit run ui/app.py
"""

from __future__ import annotations

from datetime import date, timedelta
import html
import os
from typing import Any

import httpx
import streamlit as st


DEFAULT_API_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

LABELS = [
    "Interested",
    "Needs More Info",
    "Not Interested",
    "Out of Office",
    "Unsubscribe",
]

STATUSES = [
    "RECEIVED",
    "CLASSIFIED_BY_RULE",
    "CLASSIFIED_BY_LLM",
    "AWAITING_APPROVAL",
    "PENDING_TRIAGE",
    "DRAFT_BLOCKED_NO_KB",
    "APPROVED",
    "SENT",
    "SEND_FAILED",
    "REJECTED",
    "SUPPRESSED",
    "FOLLOW_UP_SCHEDULED",
    "RECLASSIFIED",
    "SEND_BLOCKED_NO_APPROVAL",
    "SEND_BLOCKED_SUPPRESSED",
    "SEND_BLOCKED_DEMO_ALLOWLIST",
]


# ---------------------------------------------------------------------------
# FastAPI HTTP Client (the ONLY way ui/app.py communicates with the backend)
# ---------------------------------------------------------------------------


class APIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


class ReplyPilotAPIClient:
    """Thin httpx wrapper around all ReplyPilot FastAPI endpoints."""

    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 45.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.request(method, url, params=params, json=json_body)
        except httpx.HTTPError as exc:
            raise APIError(
                f"Cannot reach FastAPI at {self.base_url}. "
                f"Start it with: uvicorn app.api.main:app --reload ({exc})"
            ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise APIError(f"API {resp.status_code}: {detail}")

        return resp.json()

    # Health
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # Replies
    def list_replies(
        self,
        status_filter: str | None = None,
        classification: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if status_filter:
            params["status"] = status_filter
        if classification:
            params["classification"] = classification
        return self._request("GET", "/replies", params=params)

    def get_reply(self, reply_id: int) -> dict[str, Any]:
        return self._request("GET", f"/replies/{reply_id}")

    def ingest_reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/replies/ingest", json_body=payload)

    def review_reply(self, reply_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/replies/{reply_id}/review", json_body=payload)

    def triage_reply(self, reply_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/replies/{reply_id}/triage", json_body=payload)

    def generate_draft(self, reply_id: int) -> dict[str, Any]:
        return self._request("POST", f"/replies/{reply_id}/generate-draft")

    # Knowledge Base
    def list_kb(
        self,
        review_status: str | None = None,
        active: bool | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if review_status is not None:
            params["review_status"] = review_status
        if active is not None:
            params["active"] = active
        return self._request("GET", "/kb", params=params)

    def create_kb(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/kb", json_body=payload)

    def update_kb(self, kb_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", f"/kb/{kb_id}", json_body=payload)

    def soft_delete_kb(self, kb_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/kb/{kb_id}")

    def import_kb(self, source: str | None = None) -> dict[str, Any]:
        body = {"source": source} if source else {}
        return self._request("POST", "/kb/import", json_body=body)

    def approve_kb(self, kb_id: int) -> dict[str, Any]:
        return self._request("POST", f"/kb/{kb_id}/approve")

    def reject_kb(self, kb_id: int) -> dict[str, Any]:
        return self._request("POST", f"/kb/{kb_id}/reject")

    # Suppression
    def list_suppression(self, active_only: bool = False) -> list[dict[str, Any]]:
        return self._request("GET", "/suppression", params={"active_only": active_only})

    def undo_suppression(self, suppression_id: int) -> dict[str, Any]:
        return self._request("POST", f"/suppression/{suppression_id}/undo")

    # Mail (Gmail IMAP fetch)
    def fetch_mail(self) -> dict[str, Any]:
        return self._request("POST", "/mail/fetch")


# ---------------------------------------------------------------------------
# Neo-Brutalist CSS & Small HTML Component Helpers
# ---------------------------------------------------------------------------


NEO_BRUTALIST_CSS = """
<style>
  /* Base canvas: warm paper background + high-contrast ink */
  .stApp {
    background-color: #F5F0E8;
    color: #111111;
    font-family: 'Space Grotesk', 'Segoe UI', Arial, sans-serif;
  }

  /* Sidebar styling */
  section[data-testid="stSidebar"] {
    background-color: #EFE8DB;
    border-right: 3px solid #111111;
  }

  h1, h2, h3, h4 {
    color: #111111 !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
  }

  /* Oversized Neo-Brutalist buttons */
  div.stButton > button,
  div[data-testid="stFormSubmitButton"] > button {
    border: 3px solid #111111 !important;
    border-radius: 0px !important;
    box-shadow: 4px 4px 0px #111111 !important;
    font-weight: 800 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    padding: 0.65rem 1.25rem !important;
    min-height: 3.1rem !important;
    background-color: #FFFFFF !important;
    color: #111111 !important;
    transition: transform 0.06s ease, box-shadow 0.06s ease;
  }

  div.stButton > button:hover,
  div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translate(-1px, -1px);
    box-shadow: 6px 6px 0px #111111 !important;
  }

  div.stButton > button:active,
  div[data-testid="stFormSubmitButton"] > button:active {
    transform: translate(2px, 2px);
    box-shadow: 2px 2px 0px #111111 !important;
  }

  /* Primary buttons: punchy orange #FF6B35 */
  div.stButton > button[kind="primary"],
  div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background-color: #FF6B35 !important;
    color: #111111 !important;
  }

  /* Inputs & textareas: crisp thick black borders */
  input, textarea, div[data-baseweb="select"] > div {
    border: 2.5px solid #111111 !important;
    border-radius: 0px !important;
    background-color: #FFFFFF !important;
    color: #111111 !important;
  }

  /* Custom Neo-Brutalist cards & badges */
  .nb-card {
    background: #FFFFFF;
    border: 3px solid #111111;
    box-shadow: 5px 5px 0px #111111;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
  }

  .nb-card-lime {
    background: #B8F34A;
    border: 3px solid #111111;
    box-shadow: 5px 5px 0px #111111;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
  }

  .nb-card-orange {
    background: #FF6B35;
    border: 3px solid #111111;
    box-shadow: 5px 5px 0px #111111;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    color: #111111;
  }

  .nb-card-warn {
    background: #FFE566;
    border: 3px solid #111111;
    box-shadow: 5px 5px 0px #111111;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    color: #111111;
  }

  .nb-badge {
    display: inline-block;
    border: 2px solid #111111;
    box-shadow: 2px 2px 0px #111111;
    padding: 0.18rem 0.55rem;
    margin: 0.15rem 0.35rem 0.15rem 0;
    font-size: 0.78rem;
    font-weight: 800;
    text-transform: uppercase;
    background: #FFFFFF;
    color: #111111;
  }

  .nb-badge-lime { background: #B8F34A; }
  .nb-badge-orange { background: #FF6B35; }
  .nb-badge-yellow { background: #FFE566; }

  .nb-timeline-item {
    border-left: 4px solid #111111;
    background: #FFFFFF;
    border-top: 2px solid #111111;
    border-right: 2px solid #111111;
    border-bottom: 2px solid #111111;
    padding: 0.55rem 0.85rem;
    margin-bottom: 0.5rem;
  }
</style>
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def render_badge(text: str, tone: str = "white") -> str:
    cls = {
        "lime": "nb-badge nb-badge-lime",
        "orange": "nb-badge nb-badge-orange",
        "yellow": "nb-badge nb-badge-yellow",
    }.get(tone, "nb-badge")
    return f'<span class="{cls}">{_esc(text)}</span>'


def status_tone(status_name: str | None) -> str:
    if not status_name:
        return "white"
    if status_name in {"SENT", "APPROVED", "FOLLOW_UP_SCHEDULED"}:
        return "lime"
    if status_name in {
        "AWAITING_APPROVAL",
        "PENDING_TRIAGE",
        "DRAFT_BLOCKED_NO_KB",
        "SEND_FAILED",
        "SEND_BLOCKED_NO_APPROVAL",
        "SEND_BLOCKED_SUPPRESSED",
        "SEND_BLOCKED_DEMO_ALLOWLIST",
    }:
        return "orange"
    if status_name in {"SUPPRESSED", "REJECTED"}:
        return "yellow"
    return "white"


# ---------------------------------------------------------------------------
# Page 1: INBOX
# ---------------------------------------------------------------------------


def render_inbox_page(api: ReplyPilotAPIClient, reviewer_name: str) -> None:
    st.markdown("<h1>INBOX &amp; HUMAN REVIEW</h1>", unsafe_allow_html=True)

    # Filter & Fetch bar
    fcol1, fcol2, fcol3, fcol4 = st.columns([1.8, 1.8, 1.0, 1.5])
    with fcol1:
        selected_status = st.selectbox("Filter by Status", ["ALL"] + STATUSES, index=0)
    with fcol2:
        selected_label = st.selectbox("Filter by Label", ["ALL"] + LABELS, index=0)
    with fcol3:
        st.write("")
        if st.button("REFRESH", use_container_width=True):
            st.rerun()
    with fcol4:
        st.write("")
        if st.button("FETCH NEW EMAILS", type="primary", use_container_width=True):
            try:
                res = api.fetch_mail()
                msg = (
                    f"Gmail fetch complete — New: {res['new']} | "
                    f"Skipped (duplicates): {res['skipped']} | Ignored: {res['ignored']}"
                )
                if res.get("errors"):
                    st.warning(msg + f" | Errors: {'; '.join(res['errors'])}")
                else:
                    st.success(msg)
                if res.get("ingested_reply_ids"):
                    st.session_state["selected_reply_id"] = res["ingested_reply_ids"][-1]
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

    try:
        replies = api.list_replies(
            status_filter=None if selected_status == "ALL" else selected_status,
            classification=None if selected_label == "ALL" else selected_label,
        )
    except APIError as exc:
        st.error(str(exc))
        return

    if not replies:
        st.markdown(
            '<div class="nb-card"><b>NO REPLIES FOUND.</b> '
            "Paste a test email on the <b>Paste New Email</b> page to see it here.</div>",
            unsafe_allow_html=True,
        )
        return

    list_col, detail_col = st.columns([1.05, 1.95], gap="large")

    # Left column: filterable reply list
    with list_col:
        st.markdown(f"### REPLIES ({len(replies)})")
        if "selected_reply_id" not in st.session_state or not any(
            r["id"] == st.session_state["selected_reply_id"] for r in replies
        ):
            st.session_state["selected_reply_id"] = replies[0]["id"]

        for item in replies:
            rid = item["id"]
            is_selected = rid == st.session_state["selected_reply_id"]
            label_txt = item.get("classification") or "Unclassified"
            subj_txt = item.get("subject") or "(no subject)"
            btn_label = f"#{rid} | {item['sender_email']} — {item['current_status']}"
            if st.button(
                btn_label,
                key=f"select_reply_{rid}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            ):
                st.session_state["selected_reply_id"] = rid
                st.rerun()
            st.caption(f"{label_txt} · {subj_txt}")

    # Right column: full detail view
    with detail_col:
        reply_id = st.session_state["selected_reply_id"]
        try:
            detail = api.get_reply(reply_id)
        except APIError as exc:
            st.error(str(exc))
            return

        # Header badges
        badges = (
            render_badge(f"REPLY #{detail['id']}", "white")
            + render_badge(detail.get("classification") or "UNCLASSIFIED", "lime")
            + render_badge(f"BY: {detail.get('decided_by') or 'n/a'}", "white")
            + render_badge(detail["current_status"], status_tone(detail["current_status"]))
        )
        if detail.get("off_topic"):
            badges += render_badge("OFF-TOPIC", "orange")
        if detail.get("paused"):
            badges += render_badge(f"PAUSED: {detail.get('interrupt_type')}", "orange")

        st.markdown(f"<div style='margin-bottom:0.8rem'>{badges}</div>", unsafe_allow_html=True)

        # Sender email & separately labelled body emails + mismatch warning
        body_emails = detail.get("body_emails") or []
        body_email_str = ", ".join(body_emails) if body_emails else "None detected in body"
        reply_to_line = (
            f"<br/><b>REPLY-TO HEADER:</b> <code>{_esc(detail['reply_to'])}</code>"
            if detail.get("reply_to")
            else ""
        )
        st.markdown(
            f'<div class="nb-card">'
            f"<b>EXACT SENDER EMAIL (FROM MAIL HEADER):</b> "
            f"<code>{_esc(detail['sender_email'])}</code>{reply_to_line}<br/>"
            f"<b>EMAIL(S) FOUND IN BODY (REGEX, SEPARATE):</b> "
            f"<code>{_esc(body_email_str)}</code><br/>"
            f"<b>SUBJECT:</b> {_esc(detail.get('subject') or '(no subject)')}<br/>"
            f"<b>SOURCE:</b> {_esc(detail.get('source'))}"
            f"</div>",
            unsafe_allow_html=True,
        )

        if detail.get("email_mismatch"):
            st.markdown(
                '<div class="nb-card-orange">'
                "<b>EMAIL MISMATCH WARNING:</b> An email address inside the message body "
                f"(<code>{_esc(detail.get('contact_email_in_body'))}</code>) differs from the "
                f"mail header sender (<code>{_esc(detail['sender_email'])}</code>). "
                "Replies are always addressed to the verified mail header sender/reply-to unless you intervene."
                "</div>",
                unsafe_allow_html=True,
            )

        # Raw inbound email body
        st.markdown(
            f'<div class="nb-card"><b>INBOUND EMAIL BODY</b>'
            f'<pre style="white-space:pre-wrap;margin-top:0.5rem;font-family:inherit;">'
            f"{_esc(detail['raw_body'])}</pre></div>",
            unsafe_allow_html=True,
        )

        # Extracted JSON card
        st.markdown("### EXTRACTED JSON")
        if detail.get("extracted_json"):
            st.json(detail["extracted_json"])
        else:
            st.markdown(
                '<div class="nb-card">Decided by Stage 1 rules (no Stage 2 LLM JSON). '
                f"Follow-up date: <b>{_esc(detail.get('follow_up_after') or 'None')}</b></div>",
                unsafe_allow_html=True,
            )

        # DRAFT_BLOCKED_NO_KB banner + Generate draft button
        if detail["current_status"] == "DRAFT_BLOCKED_NO_KB":
            st.markdown(
                '<div class="nb-card-orange">'
                "<b>DRAFT BLOCKED (NO APPROVED KNOWLEDGE BASE):</b> "
                "There were zero active, approved KB entries when this email arrived, so no LLM draft was called. "
                "Approve at least one entry in <b>Knowledge Base</b>, then click below."
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("GENERATE DRAFT", type="primary", key=f"gen_draft_{reply_id}"):
                try:
                    api.generate_draft(reply_id)
                    st.success("Draft generated! Ready for human review.")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

        # Draft & Human Review section
        draft = detail.get("draft")
        if draft is not None:
            st.markdown("### DRAFT REPLY")

            # Source KB tags
            source_tags = detail.get("source_tags") or []
            if source_tags:
                tag_html = "".join(
                    render_badge(f"KB #{t['id']}: {t['title']}", "lime") for t in source_tags
                )
                st.markdown(f"<div><b>SOURCE KB TAGS:</b> {tag_html}</div>", unsafe_allow_html=True)

            # Unanswered questions warning
            unanswered = draft.get("unanswered_questions") or []
            if unanswered:
                items_html = "".join(f"<li>{_esc(q)}</li>" for q in unanswered)
                st.markdown(
                    '<div class="nb-card-warn">'
                    "<b>UNANSWERED QUESTIONS (NOT IN KB — REVIEW CAREFULLY):</b>"
                    f"<ul style='margin:0.4rem 0 0 1.2rem;'>{items_html}</ul>"
                    "</div>",
                    unsafe_allow_html=True,
                )

            # Code guardrail warnings (currency, percentages, meeting-time confirmations)
            guardrails = draft.get("guardrail_warnings") or []
            if guardrails:
                warn_html = "".join(f"<li>{_esc(w)}</li>" for w in guardrails)
                st.markdown(
                    '<div class="nb-card-orange">'
                    "<b>CODE GUARDRAIL WARNINGS:</b>"
                    f"<ul style='margin:0.4rem 0 0 1.2rem;'>{warn_html}</ul>"
                    "</div>",
                    unsafe_allow_html=True,
                )

            initial_text = draft.get("edited_body") or draft.get("draft_body") or ""
            is_review_paused = detail.get("paused") and detail.get("interrupt_type") == "human_review"

            edited_draft = st.text_area(
                "Editable Draft Body",
                value=initial_text,
                height=210,
                key=f"draft_editor_{reply_id}_{draft['id']}",
                disabled=not is_review_paused,
            )

            if is_review_paused:
                reject_note = st.text_input(
                    "Optional note (used if rejecting)",
                    key=f"reject_note_{reply_id}",
                    placeholder="Reason for rejecting this draft...",
                )
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("APPROVE", type="primary", use_container_width=True, key=f"approve_{reply_id}"):
                        try:
                            api.review_reply(
                                reply_id,
                                {"action": "approve", "approved_by": reviewer_name},
                            )
                            st.success("Approved and processed!")
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))
                with b2:
                    if st.button("EDIT & APPROVE", use_container_width=True, key=f"edit_approve_{reply_id}"):
                        try:
                            api.review_reply(
                                reply_id,
                                {
                                    "action": "edit_and_approve",
                                    "approved_by": reviewer_name,
                                    "edited_body": edited_draft,
                                },
                            )
                            st.success("Edited, approved, and processed!")
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))
                with b3:
                    if st.button("REJECT", use_container_width=True, key=f"reject_{reply_id}"):
                        try:
                            api.review_reply(
                                reply_id,
                                {"action": "reject", "note": reject_note or "Rejected in UI"},
                            )
                            st.warning("Draft rejected (nothing sent).")
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))
            else:
                meta_parts = []
                if draft.get("approved_by"):
                    meta_parts.append(f"Approved by <b>{_esc(draft['approved_by'])}</b>")
                if draft.get("sent_at"):
                    meta_parts.append(f"Sent at <code>{_esc(draft['sent_at'])}</code>")
                if draft.get("send_error"):
                    meta_parts.append(f"<b>Send Error:</b> {_esc(draft['send_error'])}")
                if meta_parts:
                    card_cls = "nb-card-orange" if draft.get("send_error") else "nb-card-lime"
                    st.markdown(
                        f'<div class="{card_cls}">' + " &nbsp;|&nbsp; ".join(meta_parts) + "</div>",
                        unsafe_allow_html=True,
                    )

        # Human Triage Panel (when paused at human_triage)
        if detail.get("paused") and detail.get("interrupt_type") == "human_triage":
            st.markdown("### HUMAN TRIAGE PANEL (NO DRAFT GENERATED)")
            t_suppress, t_snooze, t_manual, t_reclass = st.tabs(
                ["SUPPRESS", "SNOOZE", "WRITE OWN", "RECLASSIFY"]
            )

            with t_suppress:
                supp_type = st.selectbox(
                    "Suppression Type",
                    ["not_interested", "do_not_contact"],
                    key=f"triage_supp_type_{reply_id}",
                )
                supp_reason = st.text_input(
                    "Reason",
                    value="Suppressed during human triage",
                    key=f"triage_supp_reason_{reply_id}",
                )
                if st.button("SUPPRESS", type="primary", key=f"triage_supp_btn_{reply_id}"):
                    try:
                        api.triage_reply(
                            reply_id,
                            {
                                "action": "suppress",
                                "suppression_type": supp_type,
                                "reason": supp_reason,
                            },
                        )
                        st.success("Sender added to suppression list.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

            with t_snooze:
                snooze_date = st.date_input(
                    "Follow up after",
                    value=date.today() + timedelta(days=30),
                    key=f"triage_snooze_date_{reply_id}",
                )
                snooze_note = st.text_input(
                    "Note",
                    value="Snoozed in UI",
                    key=f"triage_snooze_note_{reply_id}",
                )
                if st.button("SNOOZE", type="primary", key=f"triage_snooze_btn_{reply_id}"):
                    try:
                        api.triage_reply(
                            reply_id,
                            {
                                "action": "snooze",
                                "follow_up_after": snooze_date.isoformat(),
                                "note": snooze_note,
                            },
                        )
                        st.success(f"Follow-up scheduled for {snooze_date.isoformat()}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

            with t_manual:
                manual_body = st.text_area(
                    "Write your own email reply",
                    height=160,
                    key=f"triage_manual_body_{reply_id}",
                    placeholder="Write a concise, polite reply...",
                )
                if st.button("SEND", type="primary", key=f"triage_manual_btn_{reply_id}"):
                    try:
                        api.triage_reply(
                            reply_id,
                            {
                                "action": "manual_email",
                                "body": manual_body,
                                "approved_by": reviewer_name,
                            },
                        )
                        st.success("Manual email approved and processed!")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

            with t_reclass:
                new_label = st.selectbox(
                    "New Classification",
                    LABELS,
                    key=f"triage_reclass_label_{reply_id}",
                )
                use_fu = st.checkbox("Set follow-up date?", key=f"triage_reclass_use_fu_{reply_id}")
                reclass_fu = (
                    st.date_input(
                        "Follow-up date",
                        value=date.today() + timedelta(days=30),
                        key=f"triage_reclass_fu_{reply_id}",
                    )
                    if use_fu
                    else None
                )
                if st.button("RECLASSIFY", type="primary", key=f"triage_reclass_btn_{reply_id}"):
                    payload: dict[str, Any] = {
                        "action": "reclassify",
                        "new_label": new_label,
                        "off_topic": False,
                    }
                    if reclass_fu is not None:
                        payload["follow_up_after"] = reclass_fu.isoformat()
                    try:
                        api.triage_reply(reply_id, payload)
                        st.success(f"Reclassified to {new_label}!")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

        # Status History Timeline
        st.markdown("### STATUS HISTORY TIMELINE")
        for ev in detail.get("status_history") or []:
            frm = ev.get("from_status") or "START"
            to = ev["to_status"]
            ts = str(ev["timestamp"]).replace("T", " ")[:19]
            note = ev.get("note") or ""
            st.markdown(
                f'<div class="nb-timeline-item">'
                f"<b>{_esc(frm)} &rarr; {_esc(to)}</b> "
                f"<span style='float:right;font-size:0.8rem;'><code>{_esc(ts)}</code></span>"
                f"<div style='margin-top:0.25rem;font-size:0.9rem;'>{_esc(note)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 2: KNOWLEDGE BASE
# ---------------------------------------------------------------------------


def render_kb_page(api: ReplyPilotAPIClient) -> None:
    st.markdown("<h1>KNOWLEDGE BASE</h1>", unsafe_allow_html=True)

    # Import bar
    imp_col1, imp_col2 = st.columns([2.5, 1.2])
    with imp_col1:
        source_override = st.text_input(
            "KB Source (leave blank to use KB_SOURCE from .env)",
            placeholder="data/sample_company_site.html or https://...",
        )
    with imp_col2:
        st.write("")
        if st.button("IMPORT KB", type="primary", use_container_width=True):
            try:
                summary = api.import_kb(source_override.strip() or None)
                st.success(
                    f"Imported from {summary['source']}: "
                    f"added={len(summary['added'])}, updated={len(summary['updated'])}, "
                    f"pending_revisions={len(summary['pending_revisions_for_approved'])}, "
                    f"skipped={len(summary['skipped'])}, flagged_missing={len(summary['flagged_missing'])}"
                )
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

    try:
        all_entries = api.list_kb()
    except APIError as exc:
        st.error(str(exc))
        return

    approved_active = [e for e in all_entries if e["active"] and e["review_status"] == "approved"]
    pending_entries = [e for e in all_entries if e["review_status"] == "pending_review"]

    m1, m2, m3 = st.columns(3)
    m1.metric("TOTAL ENTRIES", len(all_entries))
    m2.metric("ACTIVE & APPROVED", len(approved_active))
    m3.metric("PENDING REVIEW", len(pending_entries))

    if not approved_active:
        st.markdown(
            '<div class="nb-card-orange">'
            "<b>ZERO ACTIVE &amp; APPROVED ENTRIES:</b> "
            "Drafting is currently blocked (<code>DRAFT_BLOCKED_NO_KB</code>). "
            "Import and approve entries below to enable drafting."
            "</div>",
            unsafe_allow_html=True,
        )

    tab_queue, tab_table, tab_manage = st.tabs(
        [f"REVIEW QUEUE ({len(pending_entries)})", "ALL KB ENTRIES", "ADD / EDIT / DELETE"]
    )

    # Review Queue (original text, source badge, Approve / Edit & approve / Reject)
    with tab_queue:
        if not pending_entries:
            st.markdown(
                '<div class="nb-card-lime"><b>REVIEW QUEUE CLEAR.</b> No pending KB entries.</div>',
                unsafe_allow_html=True,
            )
        for entry in pending_entries:
            eid = entry["id"]
            src_badge = render_badge(f"SOURCE: {entry.get('source') or 'manual'}", "yellow")
            cat_badge = render_badge(f"CAT: {entry.get('category') or 'general'}", "white")
            anc_badge = (
                render_badge(f"#{entry['section_anchor']}", "lime")
                if entry.get("section_anchor")
                else ""
            )
            st.markdown(
                f'<div class="nb-card">'
                f"<div><b>KB #{eid} — {_esc(entry['title'])}</b></div>"
                f"<div style='margin:0.4rem 0;'>{src_badge}{cat_badge}{anc_badge}</div>"
                f"<div style='font-size:0.9rem;'><b>ORIGINAL TEXT:</b><br/>{_esc(entry['content'])}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            edited_title = st.text_input("Title", value=entry["title"], key=f"kb_q_title_{eid}")
            edited_content = st.text_area(
                "Edit before approving (optional)",
                value=entry["content"],
                height=110,
                key=f"kb_q_content_{eid}",
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("APPROVE", type="primary", use_container_width=True, key=f"kb_app_{eid}"):
                    try:
                        api.approve_kb(eid)
                        st.success(f"Approved KB #{eid}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            with c2:
                if st.button("EDIT & APPROVE", use_container_width=True, key=f"kb_edit_app_{eid}"):
                    try:
                        api.update_kb(eid, {"title": edited_title, "content": edited_content})
                        api.approve_kb(eid)
                        st.success(f"Edited & approved KB #{eid}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            with c3:
                if st.button("REJECT", use_container_width=True, key=f"kb_rej_{eid}"):
                    try:
                        api.reject_kb(eid)
                        st.warning(f"Rejected KB #{eid}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            st.divider()

    # Table of all KB entries
    with tab_table:
        if all_entries:
            rows = [
                {
                    "ID": e["id"],
                    "Title": e["title"],
                    "Category": e.get("category") or "",
                    "Review Status": e["review_status"],
                    "Active": e["active"],
                    "Source": e.get("source") or "",
                    "Anchor": e.get("section_anchor") or "",
                }
                for e in all_entries
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No KB entries yet. Click IMPORT KB or add one manually.")

    # Add / Edit / Soft-Delete
    with tab_manage:
        st.markdown("#### ADD NEW KB ENTRY (STARTS PENDING REVIEW)")
        with st.form("add_kb_form"):
            new_title = st.text_input("Title")
            new_category = st.text_input("Category", value="manual")
            new_content = st.text_area("Content", height=120)
            submitted = st.form_submit_button("ADD ENTRY", type="primary")
            if submitted:
                try:
                    created = api.create_kb(
                        {
                            "title": new_title,
                            "content": new_content,
                            "category": new_category or "manual",
                        }
                    )
                    st.success(f"Created KB #{created['id']} (pending review).")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

        if all_entries:
            st.markdown("#### EDIT OR SOFT-DELETE EXISTING ENTRY")
            options = {f"#{e['id']} — {e['title']} ({e['review_status']}, active={e['active']})": e for e in all_entries}
            chosen_key = st.selectbox("Select KB Entry", list(options.keys()))
            chosen = options[chosen_key]

            edit_title = st.text_input("Title", value=chosen["title"], key=f"kb_ed_t_{chosen['id']}")
            edit_cat = st.text_input("Category", value=chosen.get("category") or "", key=f"kb_ed_c_{chosen['id']}")
            edit_content = st.text_area("Content", value=chosen["content"], height=130, key=f"kb_ed_b_{chosen['id']}")

            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                if st.button("SAVE CHANGES", type="primary", use_container_width=True):
                    try:
                        api.update_kb(
                            chosen["id"],
                            {"title": edit_title, "category": edit_cat, "content": edit_content},
                        )
                        st.success(f"Updated KB #{chosen['id']}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            with ec2:
                if st.button("APPROVE ENTRY", use_container_width=True):
                    try:
                        api.approve_kb(chosen["id"])
                        st.success(f"Approved KB #{chosen['id']}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            with ec3:
                if st.button("SOFT DELETE", use_container_width=True):
                    try:
                        api.soft_delete_kb(chosen["id"])
                        st.warning(f"Soft-deleted KB #{chosen['id']} (active=False).")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))


# ---------------------------------------------------------------------------
# Page 3: SUPPRESSION LIST
# ---------------------------------------------------------------------------


def render_suppression_page(api: ReplyPilotAPIClient) -> None:
    st.markdown("<h1>SUPPRESSION LIST</h1>", unsafe_allow_html=True)

    active_only = st.checkbox("Show active suppressions only", value=False)
    try:
        entries = api.list_suppression(active_only=active_only)
    except APIError as exc:
        st.error(str(exc))
        return

    if not entries:
        st.markdown(
            '<div class="nb-card"><b>SUPPRESSION LIST IS EMPTY.</b></div>',
            unsafe_allow_html=True,
        )
        return

    for item in entries:
        sid = item["id"]
        is_active = item["active"]
        badges = (
            render_badge(item["type"], "orange" if is_active else "white")
            + render_badge(f"SOURCE: {item['source']}", "yellow")
            + render_badge("ACTIVE" if is_active else "UNDONE", "lime" if not is_active else "orange")
        )
        c1, c2 = st.columns([3.2, 1])
        with c1:
            st.markdown(
                f'<div class="nb-card">'
                f"<div><b>{_esc(item['email'])}</b></div>"
                f"<div style='margin:0.35rem 0;'>{badges}</div>"
                f"<div style='font-size:0.9rem;'><b>Reason:</b> {_esc(item.get('reason') or 'n/a')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.write("")
            if is_active:
                if st.button("UNDO", type="primary", use_container_width=True, key=f"undo_supp_{sid}"):
                    try:
                        api.undo_suppression(sid)
                        st.success(f"Undid suppression for {item['email']}.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))


# ---------------------------------------------------------------------------
# Page 4: PASTE NEW EMAIL
# ---------------------------------------------------------------------------


def render_paste_email_page(api: ReplyPilotAPIClient) -> None:
    st.markdown("<h1>PASTE NEW EMAIL</h1>", unsafe_allow_html=True)
    st.markdown(
        '<div class="nb-card">Paste a test inbound email to run Stage 1 rules &rarr; Stage 2 LLM '
        "&rarr; Routing &rarr; KB Check &rarr; Draft / Interrupt through FastAPI.</div>",
        unsafe_allow_html=True,
    )

    with st.form("paste_email_form"):
        sender_email = st.text_input("Sender Email *", placeholder="prospect@example.com")
        subject = st.text_input("Subject", placeholder="Re: AI Services — Agentic Workflows")
        source = st.selectbox("Source", ["outreach_reply", "inbound_enquiry"])
        raw_body = st.text_area(
            "Email Body *",
            height=200,
            placeholder="Hi AI Services team, we're interested in discussing an agentic AI pilot next week...",
        )
        submitted = st.form_submit_button("INGEST & RUN AGENT", type="primary")

        if submitted:
            if not sender_email.strip() or not raw_body.strip():
                st.error("Sender email and email body are required.")
            else:
                try:
                    result = api.ingest_reply(
                        {
                            "sender_email": sender_email.strip(),
                            "subject": subject.strip() or None,
                            "raw_body": raw_body.strip(),
                            "source": source,
                        }
                    )
                    st.session_state["selected_reply_id"] = result["id"]
                    st.markdown(
                        f'<div class="nb-card-lime">'
                        f"<b>INGESTED REPLY #{result['id']}!</b><br/>"
                        f"Classification: <b>{_esc(result.get('classification'))}</b> "
                        f"(decided by <code>{_esc(result.get('decided_by'))}</code>)<br/>"
                        f"Status: <b>{_esc(result['current_status'])}</b><br/>"
                        f"Open the <b>Inbox</b> page to review or take action."
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                except APIError as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="ReplyPilot — AI Services",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(NEO_BRUTALIST_CSS, unsafe_allow_html=True)

    api = ReplyPilotAPIClient(DEFAULT_API_URL)

    with st.sidebar:
        st.markdown("## REPLYPILOT")
        st.caption("AI Services — Inbound Email Agent")

        # Live SEND_MODE and DEMO_MODE badges from FastAPI /health
        try:
            health = api.health()
            send_mode = str(health.get("send_mode", "unknown")).upper()
            demo_mode = "TRUE" if health.get("demo_mode") else "FALSE"
            db_kind = str(health.get("database", "unknown")).upper()
            st.markdown(
                f'<div class="nb-card">'
                f"{render_badge(f'SEND_MODE: {send_mode}', 'lime' if send_mode == 'SIMULATED' else 'orange')}<br/>"
                f"{render_badge(f'DEMO_MODE: {demo_mode}', 'yellow' if demo_mode == 'TRUE' else 'orange')}<br/>"
                f"{render_badge(f'DB: {db_kind}', 'white')}"
                f"</div>",
                unsafe_allow_html=True,
            )
        except APIError as exc:
            st.markdown(
                f'<div class="nb-card-orange"><b>API OFFLINE</b><br/>{_esc(exc)}</div>',
                unsafe_allow_html=True,
            )

        page = st.radio(
            "NAVIGATION",
            ["Inbox", "Knowledge Base", "Suppression List", "Paste New Email"],
            index=0,
        )
        st.divider()
        reviewer_name = st.text_input("Reviewer Name", value="human-reviewer").strip() or "human-reviewer"

    if page == "Inbox":
        render_inbox_page(api, reviewer_name)
    elif page == "Knowledge Base":
        render_kb_page(api)
    elif page == "Suppression List":
        render_suppression_page(api)
    elif page == "Paste New Email":
        render_paste_email_page(api)


if __name__ == "__main__":
    main()

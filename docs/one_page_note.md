# ReplyPilot — One-Page Engineering Note

**Author:** Avni Mittal (`github.com/TheAvniMittal/reply-pilot`) | **Date:** December 20, 2026 | **Company Profile:** AI Services (Fictional)  
**Stack:** Python, LangGraph (`PostgresSaver` / `SqliteSaver`), FastAPI, Pydantic v2, SQLAlchemy, Neon PostgreSQL, Groq (`openai/gpt-oss-120b`), Gmail IMAP/SMTP, Streamlit

---

## 1. What Worked

- **Conservative Two-Stage Triage (Rules → LLM):** Pure-Python Stage 1 rules (`app/agent/rules.py`) strip quoted `>` footers, `On ... wrote:` blocks, and signatures before matching unmistakable English/Hinglish `Unsubscribe` and `Out of Office` replies (`Auto-Submitted`/`X-Autoreply` headers + return-date parsing), with a 25-word cap and veto words (`but`, `case study`, `call`, `par`) so mixed-intent emails always reach Stage 2. On our stratified 45-email dataset (`eval/dataset.json`), Stage 1 + Stage 2 (`openai/gpt-oss-120b`, `temperature=0`, strict `json_schema` + Pydantic validation + 1 retry) achieved **12/12 (100%) on `dev`** and **33/33 (100%, Macro F1 = 1.000) on held-out `test`** (7 decided by rules, 26 by LLM).
- **Durable Human-in-the-Loop via LangGraph `interrupt()`:** Binding `thread_id = str(reply_id)` and isolating `human_triage` and `human_review` into small interrupt-only nodes meant all DB writes happen *before* pausing. Resuming via `Command(resume={...})` re-runs the node cleanly with zero duplicate drafts or `status_history` rows, even across server restarts.
- **Defense-in-Depth Safety Controls:** Every hard invariant is enforced in code, not just prompts: (1) zero active+approved KB entries hard-blocks drafting (`DRAFT_BLOCKED_NO_KB`, zero LLM call); (2) `sender_email` is copied from mail headers in code while body emails are extracted by regex with a mismatch warning; (3) post-draft code guardrails flag unverified currency amounts, percentages, and meeting-time confirmations; (4) a single canonical `check_send_guard()` refuses any send without an `APPROVED` row in `status_history`, active suppression check, and `DEMO_MODE` recipient allowlist; and (5) Gmail IMAP uses `BODY.PEEK[]` and marks `\Seen` only *after* DB persistence.
- **Clean Separation & Fast Testability:** The Neo-Brutalist Streamlit UI communicates exclusively over HTTP with FastAPI (verified by an AST test), and offline mock LLM/IMAP/SMTP adapters let **106 pytest tests** run in ~5 seconds without hitting external APIs.

---

## 2. What Didn't Work (Failures & Real Friction)

- **Field-Level Extraction Gaps Despite 100% Label Accuracy:** Auditing `eval/predictions_test.json` revealed three concrete weaknesses:
  1. *Imperative asks dropped from `questions_asked`:* On `eval-032` (*"Not interested in ML, but share your case studies"*) and `eval-023` (Hinglish *"bhej do"*), the LLM left imperative requests out of `questions_asked` because there was no `?`, weakening downstream `unanswered_questions` checks.
  2. *Domain-inferred `company` & inconsistent `meeting_time_requested`:* On `eval-040`, the LLM guessed `company: "Cobalt Labs"` from the body email domain (while returning `null` on `eval-003` where `VerveHealth` appeared in `<subject>`) and missed `"next week"` in `meeting_time_requested`.
  3. *Hinglish OOO missed by Stage 1 & pronoun-only `follow_up_phrase`:* `eval-026` (*"leave par hoon... Jan 6 tak"*) fell through Stage 1 to the LLM unnecessarily, and `eval-038` extracted `"please follow up after that"` instead of preserving `"until January 20, 2027"`.
- **Infrastructure & Parsing Friction:** Neon's pooled URL (`-pooler`) initially failed startup (`PostgresSaver` requires the direct URL), and a local hotspot DNS server returned `Query refused` for `*.neon.tech` until switched to `8.8.8.8`. In `imap_client.py`, `BeautifulSoup.get_text("\n")` initially split inline `<b>` tags onto separate lines (`Hello\nAI Services\n!`)—caught immediately by unit tests and fixed by breaking only on block tags.
- **Synthetic Benchmark Ceiling:** 45 handcrafted emails cleanly verify core policies, but real production inboxes contain noisier forwarded chains, ambiguous sarcasm, and non-Latin scripts where accuracy will drop below 100%.

---

## 3. What I Would Improve With One More Week

1. **Fix Extraction & Stage-1 Edge Cases + Expand Evaluation:** Tighten `classify.py` instructions for imperative requests, no domain-guessing, and self-contained `follow_up_phrase`; add Hinglish OOO phrases to `rules.py`; expand the benchmark to 150+ noisier replies (including prompt-injection payloads) and add an automated **draft-grounding evaluator** checking every drafted claim against `kb_entries`.
2. **Production Gmail API & Multi-Turn Threads:** Replace IMAP polling + App Passwords with the **Gmail API (OAuth 2.0)** and Pub/Sub push webhooks, and link follow-up replies via `In-Reply-To`/`References` into a thread-level conversation state so ReplyPilot can handle multi-turn back-and-forth safely.
3. **Follow-Up Scheduler & Ops Readiness:** Add a background job to resurface `FOLLOW_UP_SCHEDULED` leads when `follow_up_after` arrives, add reviewer authentication (replacing the sidebar name text box), and containerize FastAPI + Streamlit via Docker Compose with structured telemetry.

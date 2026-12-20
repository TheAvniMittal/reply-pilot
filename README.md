# ReplyPilot

**ReplyPilot** is an inbound-email triage, grounded-drafting, and human-in-the-loop approval agent built for the fictional company **AI Services** (*AI/ML, generative AI and agentic systems, data science and analytics, and custom software*).

It receives inbound replies (via Gmail IMAP or manual paste), classifies them into five strict categories, extracts validated structured JSON, drafts knowledge-base-grounded replies **only** for `Interested` and `Needs More Info` leads, pauses via LangGraph `interrupt()` for human review, enforces a single canonical send guard before every send, and records every state transition in PostgreSQL.

- **Repository:** `https://github.com/TheAvniMittal/reply-pilot`
- **One-Page Engineering Note:** [docs/ReplyPilot_One_Page_Note.pdf](docs/ReplyPilot_One_Page_Note.pdf) ([Markdown source](docs/one_page_note.md))

---

## Architecture Diagram

```mermaid
flowchart TD
    GMAIL_IN[Gmail INBOX via IMAP SSL<br/>BODY.PEEK + mark Seen after save] --> API
    UI[Neo-Brutalist Streamlit UI<br/>ui/app.py - HTTP only] <--> API[FastAPI Backend<br/>app/api/main.py]

    API --> INGEST[ingest<br/>Save reply, regex body emails,<br/>check active suppression]
    INGEST --> RULES[Stage 1: rule_triage<br/>Pure Python: strip quotes/sigs,<br/>conservative Unsubscribe & OOO]

    RULES -->|Matched| ROUTE
    RULES -->|Unsure / None| LLM[Stage 2: llm_classify<br/>Groq openai/gpt-oss-120b, temp=0<br/>json_schema + Pydantic + 1 retry]
    LLM --> ROUTE[route<br/>Deterministic policy router]

    ROUTE -->|Unsubscribe<br/>always beats dates| SUPP[suppress_now<br/>do_not_contact, no draft]
    ROUTE -->|Not Interested / OOO<br/>with follow_up_after| FU[schedule_followup<br/>no draft]
    ROUTE -->|Not Interested w/o date,<br/>off_topic, or suppressed| TRIAGE[human_triage<br/>LangGraph interrupt<br/>suppress / snooze / manual / reclassify]
    ROUTE -->|Interested /<br/>Needs More Info| KB[check_kb<br/>Requires >= 1 active & approved KB]

    KB -->|0 approved KB| BLOCK[DRAFT_BLOCKED_NO_KB<br/>No LLM call]
    KB -->|>= 1 approved KB| DRAFT[draft_reply<br/>KB-grounded DraftResult<br/>+ currency/%/time guardrails]
    DRAFT --> REVIEW[human_review<br/>LangGraph interrupt<br/>approve / edit_and_approve / reject]

    TRIAGE -->|reclassify| ROUTE
    TRIAGE -->|snooze| FU
    TRIAGE -->|manual_email| SEND
    REVIEW -->|approve / edit| SEND[finalize_send<br/>Shared check_send_guard]
    REVIEW -->|reject| END_NODE((END))

    SEND -->|SEND_MODE=simulated| SIM[Mark SENT + audit log]
    SEND -->|SEND_MODE=smtp| SMTP[Gmail SMTP SSL<br/>In-Reply-To / References thread]

    API <--> DB[(Neon PostgreSQL / SQLite fallback<br/>5 App Tables + LangGraph Checkpointer)]
```

---

## Model / LLM Used

- **Provider:** Groq (`groq` Python SDK, wrapped in `app/agent/llm.py`)
- **Final Model:** `openai/gpt-oss-120b` (read from `GROQ_MODEL` in `.env`; `openai/gpt-oss-20b` supported for development if rate-limited)
- **Settings & Reliability:**
  - `temperature=0` on every call for deterministic classification, extraction, and drafting.
  - Uses Groq `json_schema` structured output (`strict: true` where supported), validated again with **Pydantic v2** (`extra="forbid"`), with **one automatic retry** feeding the exact validation error back to the model.
  - Deterministic offline **MOCK mode** (`mock=True`) powers the automated test suite (`106` pytest tests, zero network calls).
  - Evaluation outputs are cached to `eval/cache.json` keyed by model, prompt fingerprint, reference date, and email content so runs are reproducible.

---

## Key Design Decisions

| Area | Decision | Why |
|---|---|---|
| **Two-Stage Triage** | Stage 1 pure-Python conservative rules (`app/agent/rules.py`) → Stage 2 Groq LLM (`app/agent/classify.py`) | Zero-cost, deterministic handling of unmistakable `Unsubscribe` (English + Hinglish) and `Out of Office` (including `Auto-Submitted` / `X-Autoreply` headers). Strips `>` quotes, `On ... wrote:` blocks, and signatures first, and applies word-count (`<= 25`) + veto words (`but`, `case study`, `call`, `par`, etc.) so mixed-intent replies always go to the LLM. |
| **Durable Human-in-the-Loop** | LangGraph `StateGraph` with `interrupt()` + `PostgresSaver` (`SqliteSaver` fallback), `thread_id = str(reply_id)` | Each `interrupt()` (`human_triage`, `human_review`) lives in its own small node. All DB transitions happen *before* entering the interrupt node so re-execution on `Command(resume={...})` never duplicates `reply_drafts` or `status_history` rows. Checkpoints survive server restarts. |
| **Single Canonical Send Guard** | One function `check_send_guard()` (`app/mail/send_guard.py`) called by every send path (`SEND_MODE=simulated` and `smtp`) | Refuses any send unless: (1) an `APPROVED` event exists in `status_history` + draft approval metadata, (2) neither sender nor reply-to is active on `suppression_list`, and (3) when `DEMO_MODE=true`, the recipient is in `ALLOWED_RECIPIENTS`. |
| **DB-Based KB (No Embeddings)** | Pass all `active=True` AND `review_status='approved'` rows from `kb_entries` directly into the drafting prompt | For a focused company KB (~10–20 chunks under 150 words), full-context inclusion is simpler, deterministic, transparent (exact `source_kb_ids` citations), and avoids vector-retrieval misses. Zero approved entries hard-blocks drafting (`DRAFT_BLOCKED_NO_KB`, zero LLM calls). |
| **KB Re-Import Safety** | SHA-256 `content_hash` + non-destructive re-import (`app/kb_import.py`) | Unchanged chunks are skipped; changed pending chunks update in place; changed **approved** entries are never silently overwritten (a separate `[Updated]` pending revision is created); missing sections are flagged `[missing_in_source]` and never deleted. URL imports enforce timeout, 2 MB limit, custom `User-Agent`, and `robots.txt`. |
| **Post-Draft Code Guardrails** | Pure-Python checks in `app/agent/draft.py` after LLM drafting | Flags any currency amount or percentage not present in the approved KB, flags sentences that appear to confirm a specific meeting time, strips hallucinated `source_kb_ids`, and surfaces warnings directly in the review UI. |
| **Email Identity & Prompt Injection** | `sender_email` copied from mail header/request in **code**; body emails found by regex + validated with `EmailStr` | Even if a malicious email contains prompt injection, the LLM schema has no `sender_email` or `contact_email_in_body` field. Untrusted email and KB text are wrapped in `<inbound_email>` / `<knowledge_base>` data tags and explicitly marked as data, never instructions. |
| **Database & Checkpointer** | Neon PostgreSQL **direct (non-pooler)** URL with `pool_pre_ping=True` and `sslmode=require` (SQLite fallback) | `PostgresSaver.setup()` requires a direct Postgres connection (`autocommit=True` for concurrent index creation). SQLite fallback (`data/reply_pilot.db` + `data/checkpoints.sqlite`) lets anyone run locally with zero cloud setup. |
| **Gmail Demo vs Production** | IMAP (`BODY.PEEK[]` + mark `\Seen` only after DB save) + SMTP SSL with App Password; replies set `In-Reply-To` & `References` | Zero-friction local demo using a dedicated account while preserving Gmail threading. In production, swap `app/mail/` for the **Gmail API with OAuth 2.0** and Pub/Sub push webhooks. |
| **Single-Turn Scope** | Each inbound email is processed standalone (no multi-turn thread memory) | Keeps state transitions deterministic and auditable for v1; multi-turn thread tracking is scoped cleanly as future work. |
| **UI Architecture** | Neo-Brutalist Streamlit UI (`ui/app.py`) calling FastAPI endpoints exclusively via `httpx` | Strict separation of concerns (verified by AST test in `tests/test_ui.py`), and bold high-contrast controls make human-approval and safety warnings impossible to miss. |

---

## Evaluation Results

Evaluated **exclusively** on the 45-email synthetic dataset (`eval/dataset.json`, rules in `eval/LABELING.md`), stratified into `dev` (12 emails, used during prompt work) and held-out `test` (33 emails, never tuned on).

### Held-Out `test` Split (`n = 33`, `openai/gpt-oss-120b`, `temperature=0`)

- **Overall Accuracy:** **33 / 33 (100.0%)** (`dev` split: **12 / 12 = 100.0%**)
- **Macro F1:** **1.000**
- **Stage Split:** Stage 1 rules decided **7 / 33** (`7/7` correct); Stage 2 LLM decided **26 / 33** (`26/26` correct)

| Label | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Interested | 6 | 1.000 | 1.000 | 1.000 |
| Needs More Info | 8 | 1.000 | 1.000 | 1.000 |
| Not Interested | 9 | 1.000 | 1.000 | 1.000 |
| Out of Office | 5 | 1.000 | 1.000 | 1.000 |
| Unsubscribe | 5 | 1.000 | 1.000 | 1.000 |
| **Macro Average** | **33** | — | — | **1.000** |

![ReplyPilot Test Split Confusion Matrix](eval/confusion_matrix_test.png)

### Three Failure Cases (Extraction & Stage-Routing Audit on `eval/predictions_test.json`)

Because top-line classification reached 100% on the 33-email synthetic test set, auditing field-level extraction and stage routing surfaced three real failure modes:

1. **Missed imperative information requests in `questions_asked` (`eval-032`, `mixed_intent`, and `eval-023`, `hinglish`)**
   - *Input (`eval-032`):* `"Not interested in ML, but share your case studies on data analytics."`
   - *Failure:* Label was right (`Needs More Info`), but `questions_asked` returned `[]` instead of capturing the case-study request (similarly, `eval-023` captured the `?` question but dropped `"Thoda detail aur case studies bhej do please"`).
   - *Why:* The prompt asked for *"concrete questions asked"*, so the model skipped imperative asks without a `?`. Downstream, `draft_reply` relies on `questions_asked` to track `unanswered_questions`.
   - *Fix:* Update `app/agent/classify.py` to instruct extracting *"questions AND imperative information requests (even without `?`, e.g., 'share case studies', 'bhej do')"*, normalized to concise English, and add regression tests.

2. **Domain-inferred `company` & missed relative `meeting_time_requested` (`eval-040`, `unknown_sender_enquiry`)**
   - *Input:* `"Hi AI Services team, ... would love to book an intro call next week. You can also loop in our ops lead at ops-lead@cobaltlabs.example.com. Best, Nina Patel"`
   - *Failure:* The model inferred `company: "Cobalt Labs"` from the email domain even though no company name appeared in prose (while returning `company: null` on `eval-003` where `VerveHealth` *was* explicitly written in `<subject>`), and returned `meeting_time_requested: null` despite `"next week"`.
   - *Why:* Prompt rules did not forbid guessing `company` from email domains or explicitly instruct capturing relative time windows like `"next week"` consistently (also causing format drift between `"early next week"` on `eval-003` and `"2026-12-23"` on `eval-035`).
   - *Fix:* Explicitly instruct `classify.py`: *"extract `company` only when written in `<subject>` or `<body>`, never from email domains"*, and *"copy relative meeting windows verbatim into `meeting_time_requested`"*.

3. **Stage 1 rule miss on Hinglish OOO (`eval-026`) & dangling-pronoun `follow_up_phrase` (`eval-038`)**
   - *Input (`eval-026`, `hinglish`):* `"Main abhi leave par hoon aur Jan 6 tak office se bahar hoon. Wapas aakar reply karungi."`
   - *Input (`eval-038`, `soft_deferral`):* `"We're in a year-end code freeze until January 20, 2027. Not looking at anything right now, please follow up after that."`
   - *Failure:* Stage 1 rules returned `None` on `eval-026` (spending an unnecessary LLM call despite clear Hinglish OOO phrasing), and `eval-038` extracted `follow_up_phrase: "please follow up after that"` without the anchor `"until January 20, 2027"`.
   - *Why:* `OOO_PHRASES` in `app/agent/rules.py` covered Hinglish opt-outs (`band karo`, `mat bhejo`) but only English OOO phrases, and the `follow_up_phrase` rule did not require a self-contained date phrase.
   - *Fix:* Add Hinglish OOO phrases (`"leave par"`, `"chutti par"`, `"office se bahar"`) and the `"tak"` date pattern to `app/agent/rules.py`, and tighten `follow_up_phrase` guidance in `app/agent/classify.py` to include the referenced date anchor.

---

## Setup & Running Locally

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com/TheAvniMittal/reply-pilot.git
cd reply-pilot
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Configure `.env` (interactive, hidden secret input)

Run the wizard in your terminal (secrets use hidden `getpass` input and `.gitignore` protects `.env`):

```powershell
.venv\Scripts\python.exe scripts\setup_env.py
```

Verify environment variables and database connectivity (Neon direct URL or SQLite fallback):

```powershell
.venv\Scripts\python.exe scripts\check_env.py
.venv\Scripts\python.exe scripts\check_db.py
```

### 3. Creating a Gmail App Password (Demo Account)

1. Sign in to your dedicated demo Google account (never a personal primary inbox).
2. Enable **IMAP** in Gmail: **Settings → See all settings → Forwarding and POP/IMAP → Enable IMAP → Save Changes**.
3. Enable **2-Step Verification** in Google Account → **Security**.
4. Open Google Account → **Security → App passwords**, create an app password named `ReplyPilot`, and enter the 16-character password into `scripts/setup_env.py` (`GMAIL_APP_PASSWORD`).
5. Keep `SEND_MODE=simulated` and `DEMO_MODE=true` (with your own test email in `ALLOWED_RECIPIENTS`) until ready to test live SMTP (`SEND_MODE=smtp`).

> **Production path:** Replace IMAP/SMTP + App Passwords with the **Gmail API using OAuth 2.0** and Pub/Sub push notifications.

### 4. Start FastAPI and Streamlit

**Terminal 1 — FastAPI backend (`http://127.0.0.1:8000/docs`):**
```powershell
.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

**Terminal 2 — Neo-Brutalist Streamlit UI (`http://localhost:8501`):**
```powershell
.venv\Scripts\python.exe -m streamlit run ui/app.py
```

### 5. Run Tests and Evaluation

```powershell
# Full unit & API test suite (106 tests, offline mock LLM)
.venv\Scripts\python.exe -m pytest -v

# Reproducible evaluation on dev or held-out test split (uses eval/cache.json)
.venv\Scripts\python.exe eval\run_eval.py --split dev
.venv\Scripts\python.exe eval\run_eval.py --split test
```

---

## Project Structure & Endpoints

```text
reply-pilot/
├── app/
│   ├── config.py              # pydantic-settings + config/company_profile.yaml loader
│   ├── schemas.py             # Label enum, ExtractionResult, DraftResult, InboundEmailInput
│   ├── kb_import.py           # HTML/URL KB importer (robots.txt, BeautifulSoup, SHA-256 hashing)
│   ├── agent/
│   │   ├── rules.py           # Stage 1 conservative rules + quote/signature stripping
│   │   ├── llm.py             # Groq wrapper (temp=0, json_schema, Pydantic retry, mock mode)
│   │   ├── classify.py        # Stage 2 classify + extract + regex body emails
│   │   ├── draft.py           # KB-grounded drafting + currency/%/time code guardrails
│   │   └── graph.py           # 11-node LangGraph StateGraph + PostgresSaver/SqliteSaver
│   ├── db/
│   │   ├── models.py          # 5 SQLAlchemy tables
│   │   └── session.py         # Neon PostgreSQL (pool_pre_ping + sslmode) & SQLite fallback
│   ├── mail/
│   │   ├── send_guard.py      # Single canonical send guard across all send paths
│   │   ├── imap_client.py     # Gmail IMAP SSL fetcher (BODY.PEEK[] + mark seen after save)
│   │   └── smtp_client.py     # Simulated & Gmail SMTP SSL threaded sender
│   └── api/
│       ├── schemas.py         # Strict Pydantic request/response models
│       └── main.py            # FastAPI app & endpoints
├── ui/app.py                  # Neo-Brutalist Streamlit UI (API-only)
├── config/company_profile.yaml
├── data/sample_company_site.html
├── eval/                      # LABELING.md, dataset.json (45), run_eval.py, confusion matrix PNGs
├── scripts/                   # setup_env.py, check_env.py, check_db.py
├── docs/                      # One-page note (Markdown + PDF)
└── tests/                     # 106 pytest tests across schemas, DB, rules, LLM, graph, KB, API, mail, UI
```

**FastAPI Endpoints:** `GET /health`, `POST /replies/ingest`, `GET /replies`, `GET /replies/{id}`, `POST /replies/{id}/review`, `POST /replies/{id}/triage`, `POST /replies/{id}/generate-draft`, `POST /mail/fetch`, `GET /suppression`, `POST /suppression/{id}/undo`, `GET/POST/PUT/DELETE /kb`, `POST /kb/import`, `POST /kb/{id}/approve`, `POST /kb/{id}/reject`.

---

## Future Work

- Multi-turn conversation state & thread-history tracking across back-and-forth replies.
- Gmail API + OAuth 2.0 + Pub/Sub push webhooks (replacing IMAP polling & App Passwords).
- Scheduled follow-up runner to resurface `FOLLOW_UP_SCHEDULED` leads when `follow_up_after` arrives.
- Automated draft-grounding evaluation harness and multi-user authentication for reviewers.

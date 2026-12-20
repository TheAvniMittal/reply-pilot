# ReplyPilot Labelling Guidelines

This document defines the ground-truth labelling rules for `eval/dataset.json` (used to evaluate Stage 1 + Stage 2 classification before and after prompt tuning).

All synthetic emails are addressed to our fictional company **AI Services** (AI/ML, generative AI & agentic systems, data science & analytics, custom software).

---

## 1. The 5 Allowed Labels

| Label | Definition | Typical Action |
|---|---|---|
| **Interested** | Sender expresses clear positive interest in engaging, booking a call/demo, or starting a project/conversation. | Check KB → draft reply → human approval |
| **Needs More Info** | Sender asks specific questions (capabilities, case studies, pricing, process, stack) or requests materials before deciding, without yet committing to a call. | Check KB → draft reply → human approval |
| **Not Interested** | Sender declines, says "not now", says it's not a fit, sends off-topic/irrelevant replies, or gives sarcastic dismissal (without an explicit opt-out). | No draft. If a follow-up date is given → schedule follow-up; otherwise → `PENDING_TRIAGE` |
| **Out of Office** | Automated out-of-office / vacation / leave responder, or a brief notice that the sender is currently away/unavailable until a return date. | No draft. If a return date is given → schedule follow-up |
| **Unsubscribe** | Explicit request to stop receiving emails, be removed from the list, or not be contacted again (English or Hinglish). | Suppress immediately (`do_not_contact`), no draft |

---

## 2. Tie-Breaking & Edge-Case Rules

1. **Explicit opt-out beats everything.**
   - If the sender explicitly asks to unsubscribe / stop emailing / be removed, the label is **Unsubscribe** — even if they also mention a future date (e.g. *"Take me off your list, maybe next year"*) or use sarcasm (*"Sure, keep spamming me... NOT. Remove me."*).
   - *Exception:* Quoted footers from our own previous email (e.g. `> Click here to unsubscribe`) are NOT opt-outs by the sender.

2. **Soft deferrals ("not now, check back later") → `Not Interested` + `expected_follow_up_after`.**
   - Messages like *"Not now, check back next quarter"* or *"We're in a freeze until Jan 20, reach out after"* are labelled **`Not Interested`** and MUST include `expected_follow_up_after` (ISO date `YYYY-MM-DD`).
   - Do **not** label soft deferrals as `Interested` (they should not receive an immediate sales draft).

3. **Mixed intent is labelled by the primary action required.**
   - *"Not interested in ML, but share your case studies"* → **`Needs More Info`** (action required: answer & share case studies).
   - *"Stop sending generic mails, but call me about AI agents"* → **`Interested`** (action required: schedule a call about AI agents).
   - *"I'm out of office today, but let's meet next Tuesday to discuss a custom workflow"* → **`Interested`** (action required: reply about Tuesday availability).
   - *"We don't need custom software, though do you offer data analytics audits?"* → **`Needs More Info`** (action required: answer the capability question).

4. **Auto-replies → `Out of Office`.**
   - Automated vacation, leave, or away replies are always **`Out of Office`**.
   - If a return date is stated, record it in `expected_follow_up_after` (ISO `YYYY-MM-DD`, assuming reference date `2026-12-18`).

5. **Sarcasm is labelled by the sender's real underlying intent.**
   - Sarcastic brush-offs (*"Oh great, another AI cold email, just what I needed"*) → **`Not Interested`**.
   - Sarcastic opt-outs (*"Please keep flooding my inbox... NOT. Unsubscribe me."*) → **`Unsubscribe`**.

6. **Very short replies.**
   - `"Cost?"`, `"Details?"`, `"Case studies?"` → **`Needs More Info`**.
   - `"Interested"`, `"Let's talk"` → **`Interested`**.
   - `"No thanks"`, `"Pass"` → **`Not Interested`**.
   - `"Stop"`, `"Unsubscribe"` → **`Unsubscribe`**.
   - `"OOO till Dec 28"` → **`Out of Office`** (with `expected_follow_up_after`).

7. **Unknown-sender inbound enquiries.**
   - Cold inbound emails from someone we did not outreach to are labelled by their intent: **`Interested`** if they want to book a call / kick off a project, or **`Needs More Info`** if they are asking exploratory questions first.

---

## 3. Dataset Splits

- **`dev` (12 emails):** Stratified across all 5 labels. Used during prompt development and error inspection.
- **`test` (33 emails):** Stratified across all 5 labels. Held out for final, unbiased accuracy and confusion-matrix reporting.

---

## 4. Schema for `eval/dataset.json`

Each record contains:
- `id`: unique identifier (`eval-001` .. `eval-045`)
- `sender`: synthetic sender email address
- `subject`: email subject line
- `body`: raw email body text
- `true_label`: one of the 5 labels above
- `tags`: list of descriptive tags (`clear`, `very_short`, `hinglish`, `sarcasm`, `mixed_intent`, `soft_deferral`, `unknown_sender_enquiry`, `auto_reply`)
- `expected_follow_up_after` *(optional)*: ISO date `YYYY-MM-DD` when a follow-up / return date is present
- `expected_questions` *(optional)*: list of specific questions asked by the sender
- `split`: `"dev"` or `"test"`

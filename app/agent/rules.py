"""Stage 1 conservative rule-based triage (pure Python, no LLM).

Design philosophy:
- Catch ONLY unmistakable Unsubscribe and Out of Office emails.
- When in doubt, return (None, None) and let Stage 2 (the LLM) decide.
- Strip quoted reply text and signatures FIRST so old footers or quoted
  "unsubscribe" links never cause false positives.
- Every match returns a clear, human-readable reason (e.g. "matched: 'remove me'").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Any

from app.schemas import Label


# ---------------------------------------------------------------------------
# Configurable keyword & veto lists
# ---------------------------------------------------------------------------

MAX_UNSUBSCRIBE_WORDS = 25

UNSUBSCRIBE_PHRASES: tuple[str, ...] = (
    # English opt-out phrases
    "unsubscribe",
    "remove me",
    "remove my email",
    "remove my address",
    "take me off",
    "opt out",
    "opt-out",
    "stop emailing",
    "stop mailing",
    "stop sending",
    "stop contacting",
    "do not contact",
    "don't contact",
    "dont contact",
    "do not email",
    "don't email",
    "dont email",
    "never email",
    "never contact",
    "no more emails",
    "no more mails",
    # Hinglish opt-out phrases
    "band karo",
    "band kro",
    "mat bhejo",
    "mt bhejo",
    "mail mat karo",
    "email mat karo",
    "message mat karo",
    "list se hata do",
    "naam hata do",
)

# If ANY of these appear in the cleaned message, Stage 1 will NOT fire Unsubscribe
# (it returns None so Stage 2 LLM can handle mixed intent / nuance).
UNSUBSCRIBE_VETO_PHRASES: tuple[str, ...] = (
    # Contrast / pivot words
    "but",
    "however",
    "though",
    "although",
    "instead",
    "except",
    "lekin",
    "par",
    # Interest / engagement signals
    "case study",
    "case studies",
    "pricing",
    "price",
    "quote",
    "call",
    "meeting",
    "demo",
    "schedule",
    "share",
    "send me",
    "interested",
    "interested in",
    "tell me more",
    "more info",
    "more details",
    "proposal",
    "deck",
    "discuss",
    "connect",
)

# Auto-reply phrases that strongly indicate an automated Out of Office responder
OOO_AUTO_PHRASES: tuple[str, ...] = (
    "automatic reply",
    "auto-reply",
    "autoreply",
    "auto reply",
)

# General Out of Office phrases
OOO_PHRASES: tuple[str, ...] = (
    *OOO_AUTO_PHRASES,
    "out of office",
    "out of the office",
    "ooo",
    "on leave until",
    "on leave",
    "on vacation",
    "on holiday",
    "on pto",
    "away from office",
    "away from the office",
    "away from my desk",
    "currently unavailable",
    "limited access to email",
    "no access to email",
    "back in the office",
    "i will return on",
    "returning on",
    "i will be back",
)

# Past-tense OOO phrases mean the sender is ALREADY back (not currently OOO)
OOO_PAST_TENSE_GUARDS: tuple[str, ...] = (
    "was out of office",
    "was out of the office",
    "was on leave",
    "was on vacation",
    "was on holiday",
    "was on pto",
    "was away",
    "just got back",
    "sorry for the delay",
)

# Human engagement signals that veto non-header OOO matches (let LLM decide)
OOO_ENGAGEMENT_GUARDS: tuple[str, ...] = (
    "but",
    "however",
    "interested",
    "interested in",
    "case study",
    "case studies",
    "pricing",
    "demo",
    "proposal",
    "schedule a call",
    "schedule a meeting",
    "let's talk",
    "let's connect",
    "send me",
    "share your",
)

# ---------------------------------------------------------------------------
# Pre-compiled regex helpers
# ---------------------------------------------------------------------------

_RE_QUOTE_ON_WROTE = re.compile(r"^on\s+.+wrote:\s*$", re.IGNORECASE)
_RE_QUOTE_ON_START = re.compile(r"^on\s+.+", re.IGNORECASE)
_RE_QUOTE_WROTE_END = re.compile(r"wrote:\s*$", re.IGNORECASE)
_RE_ORIGINAL_MSG = re.compile(r"^-{2,}\s*original message\s*-{2,}\s*$", re.IGNORECASE)
_RE_FORWARDED_MSG = re.compile(r"^begin forwarded message:\s*$", re.IGNORECASE)
_RE_OUTLOOK_FROM = re.compile(r"^from:\s+\S+", re.IGNORECASE)
_RE_OUTLOOK_META = re.compile(r"^(sent|date|to|subject):\s+", re.IGNORECASE)

_RE_SIG_DIVIDER = re.compile(r"^(--\s*|_{3,}\s*|-{3,}\s*)$")
_RE_MOBILE_FOOTER = re.compile(
    r"^(sent from my (iphone|ipad|android|mobile|galaxy|pixel|blackberry|phone)|"
    r"sent from outlook|get outlook for (ios|android))",
    re.IGNORECASE,
)
_RE_BOILERPLATE_FOOTER = re.compile(
    r"^(to unsubscribe|unsubscribe from this|click here to unsubscribe|"
    r"you are receiving this email because|if you no longer wish to receive|"
    r"manage your email preferences)",
    re.IGNORECASE,
)

_RE_REPLY_SUBJECT_PREFIX = re.compile(r"^(re|fwd|fw)\s*:\s*", re.IGNORECASE)

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_PATTERN = "|".join(sorted(_MONTHS.keys(), key=len, reverse=True))
_WEEKDAY_OPT = r"(?:(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day)?,?\s+)?"
_ANCHOR_PATTERN = (
    r"(?:until|till|through|thru|"
    r"back\s+in\s+(?:the\s+)?office(?:\s+on)?|"
    r"will\s+be\s+back(?:\s+on)?|"
    r"back\s+on|"
    r"return(?:ing)?(?:\s+on)?|"
    r"after)"
)

_RE_DATE_ISO = re.compile(
    rf"\b{_ANCHOR_PATTERN}\s+{_WEEKDAY_OPT}(?P<year>\d{{4}})-(?P<month>\d{{1,2}})-(?P<day>\d{{1,2}})\b",
    re.IGNORECASE,
)
_RE_DATE_MDY = re.compile(
    rf"\b{_ANCHOR_PATTERN}\s+{_WEEKDAY_OPT}(?:the\s+)?"
    rf"(?P<month>{_MONTH_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:,?\s+(?P<year>\d{{4}}))?\b",
    re.IGNORECASE,
)
_RE_DATE_DMY = re.compile(
    rf"\b{_ANCHOR_PATTERN}\s+{_WEEKDAY_OPT}(?:the\s+)?"
    rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{_MONTH_PATTERN})\.?"
    rf"(?:,?\s+(?P<year>\d{{4}}))?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RuleResult:
    """Structured Stage 1 decision (label, readable reason, optional OOO return date)."""

    label: Label | None
    reason: str | None
    return_date: date | None = None


def _compile_phrase(phrase: str) -> re.Pattern[str]:
    """Match a phrase on whole-word boundaries (case-insensitive)."""
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)


_UNSUB_PATTERNS = [(p, _compile_phrase(p)) for p in UNSUBSCRIBE_PHRASES]
_UNSUB_VETO_PATTERNS = [(p, _compile_phrase(p)) for p in UNSUBSCRIBE_VETO_PHRASES]
_OOO_AUTO_PATTERNS = [(p, _compile_phrase(p)) for p in OOO_AUTO_PHRASES]
_OOO_PATTERNS = [(p, _compile_phrase(p)) for p in OOO_PHRASES]
_OOO_PAST_PATTERNS = [(p, _compile_phrase(p)) for p in OOO_PAST_TENSE_GUARDS]
_OOO_ENGAGE_PATTERNS = [(p, _compile_phrase(p)) for p in OOO_ENGAGEMENT_GUARDS]


def _find_first_match(text: str, patterns: list[tuple[str, re.Pattern[str]]]) -> str | None:
    """Return the first matching phrase from a compiled pattern list, or None."""
    for phrase, pattern in patterns:
        if pattern.search(text):
            return phrase
    return None


def strip_quoted_and_signature(body: str) -> str:
    """Remove quoted reply blocks, '>' quote lines, and signatures/footers.

    Why: Outbound emails often contain an 'unsubscribe' footer that gets quoted
    back in replies. Stripping quoted text and footers first prevents false opt-outs.
    """
    if not body:
        return ""

    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Skip individual '>' quoted lines
        if stripped.startswith(">"):
            i += 1
            continue

        # Stop at standard single-line 'On ... wrote:' quote header
        if _RE_QUOTE_ON_WROTE.match(stripped):
            break

        # Stop at Gmail's 2-line wrapped 'On <date> <person>\nwrote:' quote header
        if (
            i + 1 < len(lines)
            and _RE_QUOTE_ON_START.match(stripped)
            and _RE_QUOTE_WROTE_END.search(lines[i + 1].strip())
        ):
            break

        # Stop at '-----Original Message-----' or 'Begin forwarded message:'
        if _RE_ORIGINAL_MSG.match(stripped) or _RE_FORWARDED_MSG.match(stripped):
            break

        # Stop at Outlook-style header block ('From: ...' followed by 'Sent:/Date:/To:/Subject:')
        if _RE_OUTLOOK_FROM.match(stripped):
            lookahead = lines[i + 1 : i + 4]
            if any(_RE_OUTLOOK_META.match(nxt.strip()) for nxt in lookahead):
                break

        # Stop at signature dividers, mobile footers, or mailing-list footers
        if (
            _RE_SIG_DIVIDER.match(stripped)
            or _RE_MOBILE_FOOTER.match(stripped)
            or _RE_BOILERPLATE_FOOTER.match(stripped)
        ):
            break

        kept.append(line)
        i += 1

    return "\n".join(kept).strip()


def _resolve_date(year: int | None, month: int, day: int, reference_date: date) -> date | None:
    """Build a valid date, rolling a year-less date forward if it's >30 days in the past."""
    target_year = year if year is not None else reference_date.year
    try:
        candidate = date(target_year, month, day)
    except ValueError:
        return None

    # Example: today is Dec 18, 2026 and OOO says "back on Jan 5" -> Jan 5, 2027
    if year is None and (reference_date - candidate).days > 30:
        try:
            candidate = date(target_year + 1, month, day)
        except ValueError:
            return None

    return candidate


def extract_return_date(text: str, reference_date: date | None = None) -> date | None:
    """Extract an Out of Office return date from text if clearly stated."""
    if not text:
        return None

    ref = reference_date or date.today()

    # 1. ISO format (YYYY-MM-DD)
    match = _RE_DATE_ISO.search(text)
    if match:
        return _resolve_date(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            ref,
        )

    # 2. Month Day [, Year] (e.g., "Jan 5", "January 5, 2027")
    match = _RE_DATE_MDY.search(text)
    if match:
        month_num = _MONTHS[match.group("month").lower()]
        year_val = int(match.group("year")) if match.group("year") else None
        return _resolve_date(year_val, month_num, int(match.group("day")), ref)

    # 3. Day Month [, Year] (e.g., "5 Jan", "5th January 2027")
    match = _RE_DATE_DMY.search(text)
    if match:
        month_num = _MONTHS[match.group("month").lower()]
        year_val = int(match.group("year")) if match.group("year") else None
        return _resolve_date(year_val, month_num, int(match.group("day")), ref)

    return None


def _extract_email_parts(email: Any) -> tuple[str, str, dict[str, str]]:
    """Normalize dict, ORM/Pydantic object, or raw string into (subject, body, headers)."""
    if isinstance(email, str):
        return "", email, {}

    if isinstance(email, dict):
        subject = str(email.get("subject") or "")
        body = str(email.get("raw_body") if email.get("raw_body") is not None else (email.get("body") or ""))
        raw_headers = email.get("headers") or {}
    else:
        subject = str(getattr(email, "subject", None) or "")
        raw_body = getattr(email, "raw_body", None)
        body = str(raw_body if raw_body is not None else (getattr(email, "body", None) or ""))
        raw_headers = getattr(email, "headers", None) or {}

    headers = {str(k).strip().lower(): str(v).strip() for k, v in raw_headers.items()}
    return subject, body, headers


def _check_ooo_headers(headers: dict[str, str]) -> str | None:
    """Return a readable match reason if standard auto-reply headers are present."""
    auto_submitted = headers.get("auto-submitted", "").lower()
    if auto_submitted and auto_submitted != "no":
        return f"header: 'Auto-Submitted: {headers['auto-submitted']}'"

    x_autoreply = headers.get("x-autoreply", "").lower()
    if x_autoreply in {"yes", "true", "1"}:
        return f"header: 'X-Autoreply: {headers['x-autoreply']}'"

    precedence = headers.get("precedence", "").lower()
    if precedence in {"auto_reply", "autoreply"}:
        return f"header: 'Precedence: {headers['precedence']}'"

    return None


def _word_count(text: str) -> int:
    """Count words using alphanumeric tokens."""
    return len(re.findall(r"\b\w+\b", text))


def evaluate_rules(email: Any, reference_date: date | None = None) -> RuleResult:
    """Run Stage 1 rules and return a structured RuleResult(label, reason, return_date)."""
    subject, raw_body, headers = _extract_email_parts(email)
    cleaned_body = strip_quoted_and_signature(raw_body)
    combined_for_ooo = f"{subject}\n{cleaned_body}".strip()

    # 1. Server-level Out of Office headers (highest confidence for OOO)
    header_reason = _check_ooo_headers(headers)
    if header_reason:
        ret_date = extract_return_date(combined_for_ooo, reference_date=reference_date)
        if ret_date:
            header_reason = f"{header_reason} (return_date: {ret_date.isoformat()})"
        return RuleResult(label=Label.OUT_OF_OFFICE, reason=header_reason, return_date=ret_date)

    # 2. Conservative Unsubscribe check (short message + no veto words)
    # Use cleaned_body so a 'Re: Case Study' subject never vetoes a short "Remove me" reply.
    body_words = _word_count(cleaned_body)
    if cleaned_body:
        if body_words <= MAX_UNSUBSCRIBE_WORDS and not _find_first_match(
            cleaned_body, _UNSUB_VETO_PATTERNS
        ):
            unsub_match = _find_first_match(cleaned_body, _UNSUB_PATTERNS)
            if unsub_match:
                return RuleResult(label=Label.UNSUBSCRIBE, reason=f"matched: '{unsub_match}'")

            # If subject is NOT a reply/forward (e.g. Subject: "Unsubscribe", Body: "Thanks")
            if subject and not _RE_REPLY_SUBJECT_PREFIX.match(subject.strip()):
                if not _find_first_match(subject, _UNSUB_VETO_PATTERNS):
                    subj_match = _find_first_match(subject, _UNSUB_PATTERNS)
                    if subj_match:
                        return RuleResult(
                            label=Label.UNSUBSCRIBE, reason=f"matched: '{subj_match}'"
                        )
    elif subject:
        # Empty body: allow subject-only "Unsubscribe" if short and veto-free
        clean_subj = _RE_REPLY_SUBJECT_PREFIX.sub("", subject.strip())
        if _word_count(clean_subj) <= MAX_UNSUBSCRIBE_WORDS and not _find_first_match(
            clean_subj, _UNSUB_VETO_PATTERNS
        ):
            subj_match = _find_first_match(clean_subj, _UNSUB_PATTERNS)
            if subj_match:
                return RuleResult(label=Label.UNSUBSCRIBE, reason=f"matched: '{subj_match}'")

    # 3. Out of Office phrases (checked in subject + cleaned body)
    ooo_match = _find_first_match(combined_for_ooo, _OOO_PATTERNS)
    if ooo_match:
        # Reject past-tense mentions like "Sorry for the delay, I was out of office"
        if _find_first_match(cleaned_body, _OOO_PAST_PATTERNS):
            return RuleResult(label=None, reason=None)

        # Unless it explicitly says "automatic reply" / "auto-reply", veto if the body
        # shows human engagement/contrast so Stage 2 LLM can evaluate the nuance.
        is_explicit_auto = _find_first_match(combined_for_ooo, _OOO_AUTO_PATTERNS) is not None
        if not is_explicit_auto and _find_first_match(cleaned_body, _OOO_ENGAGE_PATTERNS):
            return RuleResult(label=None, reason=None)

        ret_date = extract_return_date(combined_for_ooo, reference_date=reference_date)
        reason = f"matched: '{ooo_match}'"
        if ret_date:
            reason = f"{reason} (return_date: {ret_date.isoformat()})"
        return RuleResult(label=Label.OUT_OF_OFFICE, reason=reason, return_date=ret_date)

    # 4. Unsure -> defer to Stage 2 LLM
    return RuleResult(label=None, reason=None)


def apply_rules(email: Any) -> tuple[Label | None, str | None]:
    """Run Stage 1 rules and return (label | None, reason | None)."""
    result = evaluate_rules(email)
    return result.label, result.reason

"""Unit tests for Stage 1 conservative rule-based triage (app/agent/rules.py)."""

from datetime import date
from types import SimpleNamespace

import pytest

from app.agent.rules import (
    apply_rules,
    evaluate_rules,
    extract_return_date,
    strip_quoted_and_signature,
)
from app.schemas import Label


# ---------------------------------------------------------------------------
# 1. Clear Unsubscribe cases (English & Hinglish)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "email,expected_phrase",
    [
        ({"body": "Unsubscribe"}, "unsubscribe"),
        ({"body": "Please remove me from your list."}, "remove me"),
        ({"body": "Stop emailing me."}, "stop emailing"),
        ({"body": "Stop sending these emails please."}, "stop sending"),
        ({"body": "Do not contact us again."}, "do not contact"),
        ({"body": "Take me off your mailing list, thanks."}, "take me off"),
        ({"body": "Opt-out please."}, "opt-out"),
        ({"body": "Bhai ye mails band karo"}, "band karo"),
        ({"body": "Please emails mat bhejo."}, "mat bhejo"),
        ({"body": "Mera naam list se hata do."}, "list se hata do"),
        ({"body": "Email mat karo please"}, "email mat karo"),
        # Empty body with direct Unsubscribe subject
        ({"subject": "Unsubscribe", "body": ""}, "unsubscribe"),
        # Re: subject mentioning "Case Study & Demo" must NOT veto a clear "Remove me" body
        (
            {
                "subject": "Re: AI Services - Case Study & Demo",
                "body": "Please remove me.",
            },
            "remove me",
        ),
        # Word-boundary check: "part" must NOT trigger Hinglish veto word "par"
        ({"body": "Remove me from this part of the mailing list."}, "remove me"),
    ],
)
def test_clear_unsubscribe_matches(email: dict, expected_phrase: str) -> None:
    label, reason = apply_rules(email)
    assert label is Label.UNSUBSCRIBE
    assert reason is not None
    assert expected_phrase in reason.lower()


# ---------------------------------------------------------------------------
# 2. Unsubscribe TRAPS (must return None so Stage 2 LLM decides)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "email",
    [
        # Required trap #1
        {"body": "Not interested in ML, but share your case studies"},
        # Required trap #2
        {"body": "Stop sending generic mails, but call me about AI agents"},
        # Contrast + pricing veto
        {"body": "Remove me from the newsletter, however send me your pricing deck."},
        # Hinglish contrast + interest veto ("par", "demo", "share")
        {"body": "Generic mails band karo, par AI agents ka demo share karo."},
        # Long email (> 25 words) containing "unsubscribe" -> too nuanced for Stage 1
        {
            "body": (
                "Hi team, thanks for reaching out about your software offerings. "
                "I looked over your note and shared it with our VP of engineering "
                "who asked whether we should unsubscribe from marketing notes while "
                "keeping the technical thread open for next month."
            )
        },
        # Required trap #3: quoted ">" footer containing "unsubscribe"
        {
            "body": (
                "Thanks, sounds helpful!\n\n"
                "> Sent by AI Services\n"
                "> Click here to unsubscribe from future emails."
            )
        },
        # Gmail "On ... wrote:" quoted block containing "unsubscribe"
        {
            "body": (
                "Can we talk next week?\n\n"
                "On Mon, Dec 14, 2026 at 10:00 AM AI Services <agenticai588@gmail.com> wrote:\n"
                "Hi there, reply UNSUBSCRIBE to opt out."
            )
        },
        # Gmail 2-line wrapped "On ...\nwrote:" quote block
        {
            "body": (
                "Yes, tell me more.\n\n"
                "On Mon, Dec 14, 2026 at 10:00 AM AI Services <agenticai588@gmail.com>\n"
                "wrote:\n"
                "Reply unsubscribe at any time."
            )
        },
        # Signature divider "--" followed by an unsubscribe footer
        {
            "body": (
                "Happy to learn more.\n"
                "--\n"
                "Priya Nair\n"
                "To unsubscribe from our company alerts, click here."
            )
        },
        # Outlook-style quoted header block containing "remove me"
        {
            "body": (
                "Looks interesting.\n\n"
                "From: AI Services <agenticai588@gmail.com>\n"
                "Sent: Monday, December 14, 2026 9:00 AM\n"
                "Subject: Quick intro\n"
                "Reply 'remove me' to opt out."
            )
        },
        # Boilerplate mailing footer without "--" divider
        {
            "body": (
                "Thanks for the note.\n"
                "You are receiving this email because you subscribed. Click here to unsubscribe."
            )
        },
    ],
)
def test_unsubscribe_traps_return_none(email: dict) -> None:
    label, reason = apply_rules(email)
    assert label is None
    assert reason is None


# ---------------------------------------------------------------------------
# 3. Clear Out of Office cases (headers & phrases + return dates)
# ---------------------------------------------------------------------------


def test_ooo_auto_submitted_header_with_return_date() -> None:
    email = {
        "subject": "Re: AI Services",
        "body": "I am away until 2027-01-05. For urgent issues please call Jane.",
        "headers": {"Auto-Submitted": "auto-replied"},
    }
    result = evaluate_rules(email, reference_date=date(2026, 12, 18))
    assert result.label is Label.OUT_OF_OFFICE
    assert result.return_date == date(2027, 1, 5)
    assert result.reason is not None and "Auto-Submitted" in result.reason
    assert "2027-01-05" in result.reason


def test_ooo_x_autoreply_header() -> None:
    email = {
        "subject": "Away from desk",
        "body": "Thanks for your note, back on Jan 8.",
        "headers": {"X-Autoreply": "yes"},
    }
    result = evaluate_rules(email, reference_date=date(2026, 12, 18))
    assert result.label is Label.OUT_OF_OFFICE
    assert result.return_date == date(2027, 1, 8)
    assert result.reason is not None and "X-Autoreply" in result.reason


def test_auto_submitted_no_does_not_trigger_ooo() -> None:
    email = {
        "subject": "Re: AI Services",
        "body": "Sounds good, let's connect next week.",
        "headers": {"Auto-Submitted": "no"},
    }
    label, reason = apply_rules(email)
    assert label is None
    assert reason is None


def test_ooo_phrase_with_month_day_rollover() -> None:
    email = {
        "subject": "Out of Office: Re: AI Services",
        "body": "Thank you for your email. I am out of office until Jan 5 with limited access to email.",
    }
    result = evaluate_rules(email, reference_date=date(2026, 12, 18))
    assert result.label is Label.OUT_OF_OFFICE
    assert result.return_date == date(2027, 1, 5)
    assert result.reason is not None and "out of office" in result.reason.lower()


def test_ooo_on_leave_until_dmy_date() -> None:
    email = {
        "subject": "Automatic reply: Quick intro",
        "body": "Hi, I am on leave until 28 Dec 2026 and will respond when I return.",
    }
    result = evaluate_rules(email, reference_date=date(2026, 12, 18))
    assert result.label is Label.OUT_OF_OFFICE
    assert result.return_date == date(2026, 12, 28)


def test_ooo_without_return_date_still_matches() -> None:
    email = {
        "subject": "Automatic reply",
        "body": "I am currently out of the office with no access to email.",
    }
    label, reason = apply_rules(email)
    assert label is Label.OUT_OF_OFFICE
    assert reason is not None and "matched:" in reason


# ---------------------------------------------------------------------------
# 4. Out of Office TRAPS & non-Stage-1 intents (must return None)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "email",
    [
        # Past tense: sender WAS out of office, not currently OOO
        {
            "body": "Sorry for the delay, I was out of office last week. Happy to chat!"
        },
        # Human mixed intent without auto-reply header -> defer to LLM
        {
            "body": "I am out of office today, but I'm interested in seeing a demo next week."
        },
        # Plain Not Interested -> Stage 1 must NOT classify Not Interested (LLM handles it)
        {"body": "No thanks, we already have an internal AI team."},
        # Clear Interested -> LLM handles it
        {"body": "Sounds great! Can we meet Tuesday at 3pm?"},
        # Clear Needs More Info -> LLM handles it
        {"body": "Do you build custom agentic systems for logistics companies?"},
        # Very short ambiguous reply -> LLM handles it
        {"body": "Ok"},
    ],
)
def test_non_stage1_and_ooo_traps_return_none(email: dict) -> None:
    label, reason = apply_rules(email)
    assert label is None
    assert reason is None


# ---------------------------------------------------------------------------
# 5. Helper & input-type checks
# ---------------------------------------------------------------------------


def test_apply_rules_accepts_object_and_string() -> None:
    obj = SimpleNamespace(subject="Re: Intro", raw_body="Please unsubscribe me.")
    label, reason = apply_rules(obj)
    assert label is Label.UNSUBSCRIBE
    assert reason == "matched: 'unsubscribe'"

    label_str, reason_str = apply_rules("Stop emailing me!")
    assert label_str is Label.UNSUBSCRIBE
    assert reason_str == "matched: 'stop emailing'"


def test_strip_quoted_and_signature_removes_mobile_footer() -> None:
    raw = "Please remove me.\n\nSent from my iPhone\nConfidential footer"
    assert strip_quoted_and_signature(raw) == "Please remove me."


def test_extract_return_date_handles_invalid_calendar_date() -> None:
    assert extract_return_date("Back on Feb 30, 2027", reference_date=date(2026, 12, 18)) is None

"""Unit tests for Pydantic schemas (Label enum, ExtractionResult, DraftResult, InboundEmailInput)."""

from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas import DraftResult, ExtractionResult, InboundEmailInput, Label


def test_label_enum_has_exact_five_values() -> None:
    expected = {
        "Interested",
        "Needs More Info",
        "Not Interested",
        "Out of Office",
        "Unsubscribe",
    }
    actual = {label.value for label in Label}
    assert actual == expected


@pytest.mark.parametrize("bad_label", ["Maybe", "Spam", "interested", "Follow Up", ""])
def test_bad_label_is_rejected(bad_label: str) -> None:
    with pytest.raises(ValidationError):
        ExtractionResult(
            label=bad_label,  # type: ignore[arg-type]
            intent="Wants to learn more about AI Services.",
        )


@pytest.mark.parametrize(
    "bad_email",
    ["not-an-email", "alice@", "@example.com", "alice@localhost", ""],
)
def test_invalid_contact_email_in_body_is_rejected(bad_email: str) -> None:
    with pytest.raises(ValidationError):
        ExtractionResult(
            label=Label.INTERESTED,
            intent="Wants a demo.",
            contact_email_in_body=bad_email,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_email", ["not-an-email", "missing-domain@", "bad email@test.com"])
def test_invalid_sender_email_is_rejected(bad_email: str) -> None:
    with pytest.raises(ValidationError):
        InboundEmailInput(
            sender_email=bad_email,  # type: ignore[arg-type]
            raw_body="Hi, can you share details?",
        )


def test_valid_extraction_result_parses_cleanly() -> None:
    result = ExtractionResult(
        label=Label.NEEDS_MORE_INFO,
        name="Asha Rao",
        company="Northstar Logistics",
        intent="Asking about agentic AI capabilities and timeline.",
        meeting_time_requested="Next Tuesday afternoon",
        questions_asked=["Do you build custom agentic systems?"],
        follow_up_after=date(2027, 1, 15),
        follow_up_phrase="mid-January",
        off_topic=False,
        contact_email_in_body="asha.rao@northstar.example.com",
    )
    assert result.label is Label.NEEDS_MORE_INFO
    assert result.contact_email_in_body == "asha.rao@northstar.example.com"


def test_draft_result_validation() -> None:
    draft = DraftResult(
        draft_body="Thanks for reaching out! Please share a few times that work for you.",
        unanswered_questions=["What is your hourly rate?"],
        source_kb_ids=[1, 2],
    )
    assert draft.source_kb_ids == [1, 2]

    # Empty draft_body must be rejected
    with pytest.raises(ValidationError):
        DraftResult(draft_body="", unanswered_questions=[], source_kb_ids=[])


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractionResult(
            label=Label.INTERESTED,
            intent="Interested in ML consulting.",
            unexpected_field="should fail",  # type: ignore[call-arg]
        )

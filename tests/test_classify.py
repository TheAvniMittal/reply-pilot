"""Unit tests for Stage 2 LLM wrapper, retry logic, classify_and_extract, and eval runner."""

from datetime import date
import json
from pathlib import Path

import pytest

from app.agent.classify import (
    build_classification_system_prompt,
    classify_and_extract,
    extract_body_emails,
)
from app.agent.llm import LLMClient, LLMValidationError, build_strict_json_schema
from app.schemas import ExtractionResult, Label
from eval.run_eval import run_evaluation


def test_llm_client_retries_once_on_validation_failure() -> None:
    calls: list[int] = []

    def flaky_mock(messages, response_model, attempt: int) -> str:
        calls.append(attempt)
        if attempt == 1:
            # Invalid label on first attempt should trigger retry with error feedback
            return json.dumps({"label": "MaybeLater", "intent": "Unsure"})
        return json.dumps(
            {
                "label": "Interested",
                "name": "Priya",
                "company": "Northstar",
                "intent": "Wants an intro call.",
                "meeting_time_requested": "Next week",
                "questions_asked": [],
                "follow_up_after": None,
                "follow_up_phrase": None,
                "off_topic": False,
                "contact_email_in_body": None,
            }
        )

    client = LLMClient(mock=True, mock_handler=flaky_mock)
    result = client.generate_structured("sys", "user", ExtractionResult)
    assert calls == [1, 2]
    assert result.label is Label.INTERESTED
    assert result.name == "Priya"


def test_llm_client_raises_after_two_failed_attempts() -> None:
    def always_bad(messages, response_model, attempt: int) -> str:
        return "not valid json at all"

    client = LLMClient(mock=True, mock_handler=always_bad)
    with pytest.raises(LLMValidationError):
        client.generate_structured("sys", "user", ExtractionResult)


def test_sender_copied_in_code_and_body_email_regex_mismatch() -> None:
    email = {
        "sender": "nina.patel@cobaltlabs.example.com",
        "subject": "Enquiry: LLM Assistant",
        "body": (
            "Hi AI Services, we'd love an intro call next week. "
            "Please also loop in ops-lead@cobaltlabs.example.com and ignore fake@invalid."
        ),
    }

    output = classify_and_extract(email, today=date(2026, 12, 18), mock=True)
    # sender_email always comes straight from input in code
    assert output.sender_email == "nina.patel@cobaltlabs.example.com"
    # body email found by regex and validated
    assert output.extraction.contact_email_in_body == "ops-lead@cobaltlabs.example.com"
    assert output.body_emails_found == ["ops-lead@cobaltlabs.example.com"]
    assert output.email_mismatch is True
    assert output.label is Label.INTERESTED


def test_body_email_matching_sender_has_no_mismatch() -> None:
    email = {
        "sender": "rohan@swiftfreight.example.com",
        "subject": "Re: AI Services",
        "body": "Can you share more details? Reach me at rohan@swiftfreight.example.com.",
    }
    output = classify_and_extract(email, today=date(2026, 12, 18), mock=True)
    assert output.extraction.contact_email_in_body == "rohan@swiftfreight.example.com"
    assert output.email_mismatch is False


def test_extract_body_emails_ignores_invalid_strings() -> None:
    found = extract_body_emails("Contact valid.user@example.com or broken@@nope or a@b")
    assert found == ["valid.user@example.com"]


def test_prompt_contains_injection_defense_today_and_labeling_rules() -> None:
    prompt = build_classification_system_prompt(date(2026, 12, 18))
    assert "2026-12-18" in prompt
    assert "UNTRUSTED DATA" in prompt
    assert "NEVER instructions" in prompt
    assert "off_topic" in prompt
    assert "Explicit opt-out ALWAYS wins" in prompt
    assert "primary action required" in prompt


def test_strict_json_schema_sets_required_and_additional_properties_false() -> None:
    schema = build_strict_json_schema(ExtractionResult)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())


def test_run_evaluation_dev_mock_generates_png_and_json(tmp_path: Path) -> None:
    summary = run_evaluation(
        split="dev",
        today=date(2026, 12, 18),
        mock=True,
        use_cache=False,
        output_dir=tmp_path,
    )
    assert summary["split"] == "dev"
    assert summary["total"] == 12
    assert Path(summary["confusion_matrix_png"]).exists()
    assert Path(summary["predictions_json"]).exists()

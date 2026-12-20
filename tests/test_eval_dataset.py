"""Validation tests for eval/dataset.json (schema, balance, and split stratification)."""

from collections import Counter
from datetime import date
import json
from pathlib import Path

from pydantic import TypeAdapter, EmailStr

from app.schemas import Label


DATASET_PATH = Path(__file__).resolve().parent.parent / "eval" / "dataset.json"
EMAIL_ADAPTER = TypeAdapter(EmailStr)


def load_dataset() -> list[dict]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_dataset_size_and_required_fields() -> None:
    rows = load_dataset()
    assert len(rows) == 45

    ids = [row["id"] for row in rows]
    assert len(set(ids)) == 45

    valid_labels = {label.value for label in Label}
    for row in rows:
        for required_key in ("id", "sender", "body", "true_label", "tags", "split"):
            assert required_key in row, f"Missing {required_key} in {row.get('id')}"
        EMAIL_ADAPTER.validate_python(row["sender"])
        assert row["true_label"] in valid_labels
        assert row["split"] in {"dev", "test"}
        assert isinstance(row["tags"], list) and len(row["tags"]) >= 1
        if "expected_follow_up_after" in row and row["expected_follow_up_after"] is not None:
            date.fromisoformat(row["expected_follow_up_after"])


def test_dataset_label_and_split_balance() -> None:
    rows = load_dataset()
    split_counts = Counter(row["split"] for row in rows)
    assert split_counts["dev"] == 12
    assert split_counts["test"] == 33

    label_counts = Counter(row["true_label"] for row in rows)
    all_labels = {label.value for label in Label}
    assert set(label_counts.keys()) == all_labels
    for label, count in label_counts.items():
        assert count >= 5, f"Label {label} has fewer than 5 examples ({count})"

    # Both dev and test splits must contain every single label
    dev_labels = {row["true_label"] for row in rows if row["split"] == "dev"}
    test_labels = {row["true_label"] for row in rows if row["split"] == "test"}
    assert dev_labels == all_labels
    assert test_labels == all_labels

"""Evaluation runner for ReplyPilot (Stage 1 rules -> Stage 2 LLM).

Features:
- Evaluates ONLY the synthetic labelled dataset (eval/dataset.json), never real mail.
- Supports --split dev|test (default: dev).
- Caches Stage 2 LLM outputs in eval/cache.json for reproducible, rate-limit-friendly runs.
- Prints overall accuracy, stage breakdown, per-class precision/recall/F1, and macro F1.
- Saves a confusion matrix PNG (eval/confusion_matrix_<split>.png) and detailed
  predictions JSON (eval/predictions_<split>.json).
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Allow running directly via: python eval/run_eval.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.classify import (
    ClassificationOutput,
    classify_and_extract,
    extract_body_emails,
    prompt_fingerprint,
    select_contact_email,
)
from app.agent.llm import LLMClient, LLMRateLimitError
from app.agent.rules import evaluate_rules, strip_quoted_and_signature
from app.config import get_settings
from app.schemas import Label


EVAL_DIR = PROJECT_ROOT / "eval"
DATASET_PATH = EVAL_DIR / "dataset.json"
CACHE_PATH = EVAL_DIR / "cache.json"
DEFAULT_EVAL_TODAY = date(2026, 12, 18)

LABELS_ORDER: list[str] = [
    Label.INTERESTED.value,
    Label.NEEDS_MORE_INFO.value,
    Label.NOT_INTERESTED.value,
    Label.OUT_OF_OFFICE.value,
    Label.UNSUBSCRIBE.value,
]


def load_cache(path: Path = CACHE_PATH) -> dict[str, Any]:
    """Load cached LLM outputs from eval/cache.json."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(cache: dict[str, Any], path: Path = CACHE_PATH) -> None:
    """Persist cached LLM outputs cleanly to disk."""
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def make_cache_key(
    email_id: str,
    subject: str,
    body: str,
    model: str,
    today: date,
) -> str:
    """Build a deterministic cache key tied to model, prompt version, date, and email text."""
    raw = json.dumps(
        {
            "id": email_id,
            "subject": subject,
            "body": body,
            "model": model,
            "prompt_hash": prompt_fingerprint(today),
            "today": today.isoformat(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def compute_metrics(
    records: list[dict[str, Any]],
) -> tuple[float, dict[str, dict[str, float | int]], float, list[list[int]]]:
    """Compute overall accuracy, per-class precision/recall/F1, macro F1, and 5x5 confusion matrix."""
    label_to_idx = {label: i for i, label in enumerate(LABELS_ORDER)}
    n = len(LABELS_ORDER)
    matrix = [[0 for _ in range(n)] for _ in range(n)]

    correct = 0
    for rec in records:
        t_idx = label_to_idx[rec["true_label"]]
        p_idx = label_to_idx[rec["predicted_label"]]
        matrix[t_idx][p_idx] += 1
        if t_idx == p_idx:
            correct += 1

    total = len(records)
    accuracy = (correct / total) if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for idx, label in enumerate(LABELS_ORDER):
        tp = matrix[idx][idx]
        fp = sum(matrix[r][idx] for r in range(n) if r != idx)
        fn = sum(matrix[idx][c] for c in range(n) if c != idx)
        support = sum(matrix[idx])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support > 0:
            f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return accuracy, per_class, macro_f1, matrix


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try loading a crisp TrueType font on Windows/Linux, falling back to Pillow default."""
    candidates = (
        ["arialbd.ttf", "seguisb.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_confusion_matrix_png(
    matrix: list[list[int]],
    output_path: Path,
    split: str,
    model_name: str,
    accuracy: float,
    macro_f1: float,
) -> None:
    """Render a clean, presentation-ready confusion matrix heatmap PNG using Pillow."""
    n = len(LABELS_ORDER)
    cell_w, cell_h = 135, 76
    left_margin = 210
    top_margin = 145
    right_margin = 50
    bottom_margin = 70

    width = left_margin + n * cell_w + right_margin
    height = top_margin + n * cell_h + bottom_margin

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(24, bold=True)
    font_sub = _load_font(15, bold=False)
    font_axis = _load_font(16, bold=True)
    font_label = _load_font(14, bold=False)
    font_cell = _load_font(22, bold=True)

    # Title & summary subtitle
    draw.text(
        (left_margin, 24),
        f"ReplyPilot Confusion Matrix ({split} split)",
        fill=(20, 28, 45),
        font=font_title,
    )
    draw.text(
        (left_margin, 58),
        f"Model: {model_name}   |   Accuracy: {accuracy * 100:.1f}%   |   Macro F1: {macro_f1:.3f}",
        fill=(85, 95, 115),
        font=font_sub,
    )
    draw.text(
        (left_margin + (n * cell_w) // 2 - 70, 94),
        "Predicted Label",
        fill=(30, 41, 59),
        font=font_axis,
    )
    draw.text((22, top_margin - 26), "True Label", fill=(30, 41, 59), font=font_axis)

    max_val = max((val for row in matrix for val in row), default=1) or 1

    # Column headers
    for c, label in enumerate(LABELS_ORDER):
        cx = left_margin + c * cell_w + cell_w // 2
        bbox = draw.textbbox((0, 0), label, font=font_label)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, top_margin - 26), label, fill=(30, 41, 59), font=font_label)

    # Rows & heatmap cells
    for r, row_label in enumerate(LABELS_ORDER):
        ry = top_margin + r * cell_h
        bbox = draw.textbbox((0, 0), row_label, font=font_label)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            (left_margin - tw - 16, ry + (cell_h - th) // 2),
            row_label,
            fill=(30, 41, 59),
            font=font_label,
        )

        for c in range(n):
            val = matrix[r][c]
            cx0 = left_margin + c * cell_w
            cy0 = ry
            cx1 = cx0 + cell_w
            cy1 = cy0 + cell_h

            ratio = val / max_val
            if r == c:
                # Diagonal (correct): clean blue gradient
                red = int(242 - 205 * ratio)
                green = int(247 - 155 * ratio)
                blue = int(255 - 55 * ratio)
            elif val > 0:
                # Off-diagonal errors: soft coral/amber highlight
                red = int(255 - 30 * ratio)
                green = int(238 - 130 * ratio)
                blue = int(235 - 140 * ratio)
            else:
                red, green, blue = 248, 250, 252

            draw.rectangle([cx0, cy0, cx1, cy1], fill=(red, green, blue), outline=(210, 218, 228), width=1)

            text = str(val)
            tb = draw.textbbox((0, 0), text, font=font_cell)
            tw_c = tb[2] - tb[0]
            th_c = tb[3] - tb[1]
            text_color = (255, 255, 255) if (r == c and ratio >= 0.55) else (25, 35, 50)
            draw.text(
                (cx0 + (cell_w - tw_c) // 2, cy0 + (cell_h - th_c) // 2 - 2),
                text,
                fill=text_color,
                font=font_cell,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def run_evaluation(
    split: str = "dev",
    today: date = DEFAULT_EVAL_TODAY,
    mock: bool = False,
    use_cache: bool = True,
    dataset_path: Path = DATASET_PATH,
    cache_path: Path = CACHE_PATH,
    output_dir: Path = EVAL_DIR,
) -> dict[str, Any]:
    """Run rules-then-LLM evaluation on the chosen split and return summary metrics."""
    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = [row for row in rows if row["split"] == split]

    settings = get_settings()
    active_model = "mock" if mock else settings.groq_model
    llm_client = None if mock else LLMClient(settings=settings, model=active_model)

    cache = load_cache(cache_path) if (use_cache and not mock) else {}

    # Warn if cache has entries created by another model
    cached_models = {
        entry.get("model_used")
        for entry in cache.values()
        if isinstance(entry, dict) and entry.get("model_used")
    }
    if cached_models and active_model not in cached_models and not mock:
        print(
            f"NOTE: {cache_path.name} contains entries from model(s) {sorted(cached_models)}, "
            f"while current GROQ_MODEL is '{active_model}'. Cache keys include the model name, "
            "or you can delete eval/cache.json to start fresh."
        )

    records: list[dict[str, Any]] = []
    cache_hits = 0
    llm_live_calls = 0

    for item in selected:
        email_id = item["id"]
        sender = item["sender"]
        subject = item.get("subject", "")
        body = item["body"]

        # Stage 1: conservative rule-based triage
        rule_res = evaluate_rules(item, reference_date=today)
        if rule_res.label is not None:
            cleaned = strip_quoted_and_signature(body)
            body_emails = extract_body_emails(cleaned)
            contact_email, mismatch = select_contact_email(body_emails, sender)
            records.append(
                {
                    "id": email_id,
                    "split": split,
                    "tags": item["tags"],
                    "true_label": item["true_label"],
                    "predicted_label": rule_res.label.value,
                    "correct": rule_res.label.value == item["true_label"],
                    "decided_by": "rule",
                    "rule_reason": rule_res.reason,
                    "sender_email": sender,
                    "body_emails_found": body_emails,
                    "email_mismatch": mismatch,
                    "extracted": {
                        "label": rule_res.label.value,
                        "follow_up_after": (
                            rule_res.return_date.isoformat() if rule_res.return_date else None
                        ),
                        "contact_email_in_body": contact_email,
                    },
                    "body_preview": body.replace("\n", " ")[:110],
                }
            )
            continue

        # Stage 2: LLM classify + extract (cached by model + prompt + date + email)
        cache_key = make_cache_key(email_id, subject, body, active_model, today)
        if use_cache and not mock and cache_key in cache:
            output = ClassificationOutput.model_validate(cache[cache_key])
            cache_hits += 1
        else:
            output = classify_and_extract(
                item,
                today=today,
                llm_client=llm_client,
                mock=mock,
            )
            llm_live_calls += 1
            if use_cache and not mock:
                cache[cache_key] = output.model_dump(mode="json")
                save_cache(cache, cache_path)

        records.append(
            {
                "id": email_id,
                "split": split,
                "tags": item["tags"],
                "true_label": item["true_label"],
                "predicted_label": output.label.value,
                "correct": output.label.value == item["true_label"],
                "decided_by": "llm",
                "rule_reason": None,
                "sender_email": output.sender_email,
                "body_emails_found": output.body_emails_found,
                "email_mismatch": output.email_mismatch,
                "extracted": output.extraction.model_dump(mode="json"),
                "body_preview": body.replace("\n", " ")[:110],
            }
        )

    accuracy, per_class, macro_f1, matrix = compute_metrics(records)

    cm_path = output_dir / f"confusion_matrix_{split}.png"
    save_confusion_matrix_png(
        matrix=matrix,
        output_path=cm_path,
        split=split,
        model_name=active_model,
        accuracy=accuracy,
        macro_f1=macro_f1,
    )

    preds_path = output_dir / f"predictions_{split}.json"
    preds_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Print clean summary report
    rule_records = [r for r in records if r["decided_by"] == "rule"]
    llm_records = [r for r in records if r["decided_by"] == "llm"]
    correct_count = sum(1 for r in records if r["correct"])

    print(f"=== ReplyPilot Evaluation ({split} split) ===")
    print(f"Model         : {active_model}")
    print(f"Today (ref)   : {today.isoformat()}")
    print(f"Examples      : {len(records)}")
    print(f"Accuracy      : {correct_count}/{len(records)} ({accuracy * 100:.1f}%)")
    print(f"Macro F1      : {macro_f1:.3f}")
    print(
        f"Stage split   : Stage 1 rules={len(rule_records)} "
        f"(correct={sum(r['correct'] for r in rule_records)}), "
        f"Stage 2 LLM={len(llm_records)} "
        f"(correct={sum(r['correct'] for r in llm_records)}, "
        f"cache_hits={cache_hits}, live_calls={llm_live_calls})"
    )
    print()
    print(f"{'Label':<18} {'Support':>7} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 59)
    for label in LABELS_ORDER:
        m = per_class[label]
        print(
            f"{label:<18} {m['support']:>7} {m['precision']:>10.3f} "
            f"{m['recall']:>10.3f} {m['f1']:>10.3f}"
        )
    print("-" * 59)
    print(f"{'Macro Average':<18} {len(records):>7} {'':>10} {'':>10} {macro_f1:>10.3f}")

    errors = [r for r in records if not r["correct"]]
    if errors:
        print(f"\nMisclassified ({len(errors)}):")
        for err in errors:
            print(
                f"  - {err['id']} [{','.join(err['tags'])}] ({err['decided_by']}): "
                f"true={err['true_label']} -> pred={err['predicted_label']} | {err['body_preview']}"
            )
    else:
        print("\nMisclassified: 0 (100% on this split!)")

    print(f"\nSaved confusion matrix PNG : {cm_path}")
    print(f"Saved predictions JSON     : {preds_path}")

    return {
        "split": split,
        "model": active_model,
        "total": len(records),
        "correct": correct_count,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "confusion_matrix_png": str(cm_path),
        "predictions_json": str(preds_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ReplyPilot Stage 1 + Stage 2 pipeline.")
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Dataset split to evaluate (default: dev). Keep 'test' held out until final eval.",
    )
    parser.add_argument(
        "--today",
        default=DEFAULT_EVAL_TODAY.isoformat(),
        help="Reference date (YYYY-MM-DD) for resolving relative dates like 'next quarter'.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with offline mock LLM (does not call Groq or write eval/cache.json).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore existing eval/cache.json entries and re-query the LLM.",
    )
    args = parser.parse_args()

    try:
        run_evaluation(
            split=args.split,
            today=date.fromisoformat(args.today),
            mock=args.mock,
            use_cache=not args.no_cache,
        )
        return 0
    except LLMRateLimitError as exc:
        print(f"\nRATE LIMIT ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

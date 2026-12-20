"""Verify which ReplyPilot environment variables are set without EVER printing secrets."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"

SECRET_KEYS = {
    "DATABASE_URL",
    "GROQ_API_KEY",
    "GMAIL_APP_PASSWORD",
}

EXPECTED_KEYS = [
    ("DATABASE_URL", "Optional (blank = SQLite fallback)"),
    ("GROQ_API_KEY", "Required for live Groq LLM calls"),
    ("GROQ_MODEL", "Default: openai/gpt-oss-120b"),
    ("GMAIL_ADDRESS", "Default: agenticai588@gmail.com"),
    ("GMAIL_APP_PASSWORD", "Optional until Gmail IMAP/SMTP step"),
    ("SEND_MODE", "Default: simulated"),
    ("DEMO_MODE", "Default: true"),
    ("ALLOWED_RECIPIENTS", "Required when DEMO_MODE=true & SEND_MODE=smtp"),
    ("INGEST_ALLOWED_SENDERS", "Optional IMAP sender allowlist"),
    ("KB_SOURCE", "Default: data/sample_company_site.html"),
]


def load_dotenv_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from .env using python-dotenv if available, else a simple parser."""
    if not path.exists():
        return {}

    try:
        from dotenv import dotenv_values

        raw = dotenv_values(path)
        return {k: (v or "") for k, v in raw.items() if k}
    except ImportError:
        values: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
        return values


def main() -> int:
    print("=== ReplyPilot Environment Check ===")

    # Check .gitignore safety
    gitignore_ok = (
        GITIGNORE_PATH.exists()
        and ".env" in [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    )
    print(f".gitignore protects .env : {'YES' if gitignore_ok else 'NO (WARNING!)'}")
    print(f".env file present        : {'YES' if ENV_PATH.exists() else 'NO (run scripts/setup_env.py)'}")
    print()

    file_values = load_dotenv_file(ENV_PATH)

    for key, note in EXPECTED_KEYS:
        # Process environment overrides .env, matching pydantic-settings / dotenv behavior
        val = os.environ.get(key)
        if val is None:
            val = file_values.get(key, "")
        val = val.strip()

        if key in SECRET_KEYS:
            if val:
                status = "SET (hidden)"
            else:
                status = "NOT SET (SQLite fallback)" if key == "DATABASE_URL" else "NOT SET"
        else:
            status = f"SET = {val}" if val else "NOT SET"

        print(f"{key:<24} : {status:<36} | {note}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

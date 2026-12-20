"""Interactive terminal wizard to create the local .env file for ReplyPilot.

Design goals:
- Uses ONLY the Python standard library so it works before installing packages.
- Uses getpass() for secrets so sensitive values are never echoed to the screen.
- Refuses to write .env unless .gitignore already protects .env.
"""

from __future__ import annotations

import getpass
from pathlib import Path
import sys


# Project root is one folder above scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"
ENV_PATH = PROJECT_ROOT / ".env"

# Ordered list of every variable needed by ReplyPilot.
# Each tuple: (key, description, default_value, is_secret, allowed_values)
ENV_FIELDS: list[tuple[str, str, str, bool, tuple[str, ...] | None]] = [
    (
        "DATABASE_URL",
        "Neon PostgreSQL DIRECT (non-pooler) connection string.\n"
        "Leave blank (just press Enter) to fall back to local SQLite.",
        "",
        True,
        None,
    ),
    (
        "GROQ_API_KEY",
        "Your Groq API key (from console.groq.com). Required for live LLM calls.",
        "",
        True,
        None,
    ),
    (
        "GROQ_MODEL",
        "Groq model name. Final model: openai/gpt-oss-120b (openai/gpt-oss-20b is fine in dev).",
        "openai/gpt-oss-120b",
        False,
        None,
    ),
    (
        "GMAIL_ADDRESS",
        "Dedicated demo Gmail address used for IMAP (receive) and SMTP (send).",
        "agenticai588@gmail.com",
        False,
        None,
    ),
    (
        "GMAIL_APP_PASSWORD",
        "16-character Gmail App Password for the demo account.\n"
        "Can be skipped for now (press Enter) and added later.",
        "",
        True,
        None,
    ),
    (
        "SEND_MODE",
        "How approved replies are sent: 'simulated' (safe default, no real email) or 'smtp'.",
        "simulated",
        False,
        ("simulated", "smtp"),
    ),
    (
        "DEMO_MODE",
        "Safety guard ('true' or 'false'). When 'true', SMTP only sends to ALLOWED_RECIPIENTS.",
        "true",
        False,
        ("true", "false"),
    ),
    (
        "ALLOWED_RECIPIENTS",
        "Comma-separated list of YOUR OWN test email addresses allowed in DEMO_MODE=true.\n"
        "Example: me@gmail.com,my.alt@gmail.com",
        "",
        False,
        None,
    ),
    (
        "INGEST_ALLOWED_SENDERS",
        "Optional comma-separated list of sender emails to accept when polling Gmail.\n"
        "Leave blank to allow any sender.",
        "",
        False,
        None,
    ),
    (
        "KB_SOURCE",
        "Path to the local HTML file used to import knowledge-base entries.",
        "data/sample_company_site.html",
        False,
        None,
    ),
]


def ensure_gitignore_protects_env() -> bool:
    """Verify .gitignore exists and contains a rule ignoring .env."""
    if not GITIGNORE_PATH.exists():
        return False
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    return ".env" in lines


def prompt_value(
    key: str,
    description: str,
    default: str,
    is_secret: bool,
    allowed_values: tuple[str, ...] | None,
) -> str:
    """Ask the user for a single .env value with validation and hidden input for secrets."""
    print()
    tag = "[SECRET - hidden input]" if is_secret else "[plain input]"
    print(f"--- {key} {tag} ---")
    print(description)

    while True:
        if is_secret:
            raw = getpass.getpass(f"Enter {key} (input hidden, Enter to leave blank): ").strip()
        else:
            prompt_suffix = f" [default: {default}]" if default else ""
            raw = input(f"Enter {key}{prompt_suffix}: ").strip()

        value = raw if raw else default

        # Normalize and validate constrained fields (like SEND_MODE and DEMO_MODE)
        if allowed_values is not None:
            normalized = value.lower()
            if normalized not in allowed_values:
                print(f"Please enter one of: {', '.join(allowed_values)}")
                continue
            return normalized

        return value


def main() -> int:
    print("==========================================")
    print("  ReplyPilot — Interactive .env Setup")
    print("==========================================")
    print("Secrets are read with hidden input and saved ONLY to your local .env file.")
    print("NEVER paste secrets into chat or commit .env to Git.")

    # Safety check: refuse to create .env if .gitignore doesn't ignore it
    if not ensure_gitignore_protects_env():
        print("\nERROR: .gitignore does not exist or does not contain '.env'.")
        print("Add '.env' to .gitignore first before creating .env.")
        return 1

    if ENV_PATH.exists():
        print(f"\nNote: {ENV_PATH.name} already exists.")
        answer = input("Overwrite it? (y/N): ").strip().lower()
        if answer not in ("y", "yes"):
            print("Cancelled. Existing .env was not modified.")
            return 0

    collected: dict[str, str] = {}
    for key, description, default, is_secret, allowed_values in ENV_FIELDS:
        collected[key] = prompt_value(key, description, default, is_secret, allowed_values)

    lines = [
        "# Generated by scripts/setup_env.py — DO NOT COMMIT THIS FILE",
    ]
    for key, _, _, _, _ in ENV_FIELDS:
        lines.append(f"{key}={collected[key]}")

    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n==========================================")
    print("Saved .env successfully (secret values not displayed).")
    print("Next step: run 'python scripts/check_env.py' to verify your configuration.")
    print("==========================================")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nSetup cancelled by user.")
        raise SystemExit(130)

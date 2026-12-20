"""Database health-check script for ReplyPilot.

What it does:
1. Connects to Neon PostgreSQL (if DATABASE_URL is set) or local SQLite fallback.
2. Retries with clear messages in case Neon is waking up from autosuspend (sleep).
3. Creates all 5 SQLAlchemy tables.
4. Inserts one test row into inbound_replies, reads it back, and deletes it cleanly.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from sqlalchemy import text
from sqlalchemy.exc import OperationalError

# Allow running directly via: python scripts/check_db.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.models import InboundReply
from app.db.session import SessionLocal, engine, init_db


RETRY_DELAYS_SECONDS = (3, 6, 10)


def connect_with_retry() -> None:
    """Test DB connectivity, retrying if a sleeping Neon database needs time to wake up."""
    total_attempts = len(RETRY_DELAYS_SECONDS) + 1
    for attempt in range(1, total_attempts + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print(f"Connection succeeded on attempt {attempt}/{total_attempts}.")
            return
        except OperationalError as exc:
            if attempt == total_attempts:
                print(f"ERROR: Could not connect after {total_attempts} attempts.")
                print(f"Details: {exc.__class__.__name__}")
                raise
            delay = RETRY_DELAYS_SECONDS[attempt - 1]
            print(
                f"Connection attempt {attempt}/{total_attempts} failed "
                f"(Neon database may be waking from sleep). Retrying in {delay}s..."
            )
            time.sleep(delay)


def main() -> int:
    settings = get_settings()
    backend_label = (
        "Neon PostgreSQL (DATABASE_URL set; credentials hidden)"
        if settings.is_postgres
        else "SQLite fallback (data/reply_pilot.db)"
    )

    print("=== ReplyPilot Database Check ===")
    print(f"Backend: {backend_label}")

    # 1. Connect (with retry for Neon cold start)
    connect_with_retry()

    # 2. Create all tables
    init_db()
    print("Tables verified / created successfully.")

    # 3. Insert, read back, and delete one test row
    test_reply_id: int | None = None
    with SessionLocal() as session:
        test_row = InboundReply(
            sender_email="db-check@example.com",
            subject="ReplyPilot DB connectivity check",
            raw_body="Temporary row inserted by scripts/check_db.py.",
            source="outreach_reply",
            current_status="RECEIVED",
        )
        session.add(test_row)
        session.commit()
        session.refresh(test_row)
        test_reply_id = test_row.id
        print(f"Inserted test row with id={test_reply_id}.")

        # Read it back
        loaded = session.get(InboundReply, test_reply_id)
        if loaded is None or loaded.sender_email != "db-check@example.com":
            print("ERROR: Inserted row could not be read back accurately.")
            return 1
        print(f"Read back row id={loaded.id} (sender={loaded.sender_email}, status={loaded.current_status}).")

        # Delete it so the database stays clean
        session.delete(loaded)
        session.commit()

        verify_gone = session.get(InboundReply, test_reply_id)
        if verify_gone is not None:
            print("ERROR: Failed to delete test row.")
            return 1
        print(f"Deleted test row id={test_reply_id} cleanly.")

    print("=== Database check PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests verifying ui/app.py syntax, Neo-Brutalist theme, and strict API-only architecture."""

from __future__ import annotations

import ast
from pathlib import Path


UI_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"


def test_ui_parses_cleanly_and_uses_only_api_not_db_or_agent() -> None:
    source = UI_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    # Architecture rule: Streamlit UI must ONLY call FastAPI endpoints, never DB/agent internals
    forbidden_prefixes = ("sqlalchemy", "app.db", "app.agent", "app.mail", "app.kb_import", "app.config", "groq", "langgraph")
    for mod in imported_modules:
        assert not mod.startswith(forbidden_prefixes), f"UI must not import backend module '{mod}'"

    assert "httpx" in imported_modules
    assert "streamlit" in imported_modules


def test_ui_contains_neo_brutalist_palette_and_all_four_pages() -> None:
    source = UI_PATH.read_text(encoding="utf-8")
    assert "#F5F0E8" in source
    assert "#FF6B35" in source
    assert "#B8F34A" in source
    for page_name in ("Inbox", "Knowledge Base", "Suppression List", "Paste New Email"):
        assert page_name in source
    assert "SEND_MODE" in source
    assert "DEMO_MODE" in source
    assert "DRAFT_BLOCKED_NO_KB" in source

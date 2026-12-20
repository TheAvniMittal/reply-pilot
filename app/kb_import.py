"""Knowledge-base importer for ReplyPilot (app/kb_import.py).

Reads HTML from a local file or HTTP(S) URL configured in KB_SOURCE:
- For URLs: enforces timeout, max byte size, custom User-Agent, and robots.txt.
- Parses with BeautifulSoup, stripping script, style, nav, footer, and form tags.
- Chunks by headings into self-contained entries under ~150 words, copying source wording verbatim.
- Every newly imported entry starts as review_status='pending_review' and active=False.
- Re-import behavior:
    * Unchanged (same content_hash) -> skip (no duplicates).
    * Changed & not yet approved    -> update in place, keep pending_review + active=False.
    * Changed & already approved    -> NEVER silently overwrite the approved human entry;
      add a separate pending_review revision candidate for human comparison.
    * Missing from source           -> flag as [missing_in_source], NEVER delete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup, Tag
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import PROJECT_ROOT, Settings, get_settings
from app.db.models import KBEntry


DEFAULT_USER_AGENT = "ReplyPilotKBImporter/1.0"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_BYTES = 2 * 1024 * 1024  # 2 MB
DEFAULT_MAX_CHUNK_WORDS = 150
MISSING_FLAG = "[missing_in_source]"
UPDATE_ANCHOR_MARKER = "__update_"

_STRIP_TAGS = ("script", "style", "nav", "footer", "form", "noscript", "svg")
_HEADING_TAGS = ("h1", "h2", "h3", "h4")
_CONTENT_TAGS = ("p", "li", "dt", "dd", "blockquote")


class KBImportError(RuntimeError):
    """Base error for KB import failures."""


class RobotsDisallowedError(KBImportError):
    """Raised when a website's robots.txt disallows fetching the target URL."""


class ContentTooLargeError(KBImportError):
    """Raised when a fetched URL response exceeds the configured byte limit."""


@dataclass(frozen=True)
class ParsedKBChunk:
    """Single self-contained KB chunk extracted from HTML."""

    title: str
    content: str
    category: str
    source: str
    section_anchor: str
    content_hash: str


@dataclass
class KBImportSummary:
    """Counts and IDs affected during an import_kb_from_source run."""

    source: str
    added: list[int] = field(default_factory=list)
    updated: list[int] = field(default_factory=list)
    pending_revisions_for_approved: list[int] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)
    flagged_missing: list[int] = field(default_factory=list)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_whitespace(text: str) -> str:
    """Collapse HTML source indentation/newlines while keeping wording verbatim."""
    return " ".join(text.split()).strip()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def compute_content_hash(title: str, content: str) -> str:
    """Deterministic SHA-256 hash used to detect unchanged vs changed KB entries."""
    payload = f"{title.strip()}\n{content.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_long_paragraphs(paragraphs: list[str], max_words: int) -> list[str]:
    """Split a heading's paragraphs into chunks of at most ~max_words without paraphrasing."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    def _flush() -> None:
        nonlocal current_parts, current_words
        if current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = []
            current_words = 0

    for para in paragraphs:
        words = para.split()
        if not words:
            continue

        # If a single paragraph exceeds max_words, split it cleanly on sentence boundaries
        if len(words) > max_words:
            _flush()
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sent_parts: list[str] = []
            sent_words = 0
            for sent in sentences:
                sw = len(sent.split())
                if sent_parts and sent_words + sw > max_words:
                    chunks.append(" ".join(sent_parts))
                    sent_parts = [sent]
                    sent_words = sw
                else:
                    sent_parts.append(sent)
                    sent_words += sw
            if sent_parts:
                chunks.append(" ".join(sent_parts))
            continue

        if current_parts and current_words + len(words) > max_words:
            _flush()

        current_parts.append(para)
        current_words += len(words)

    _flush()
    return chunks


def _find_anchor(heading: Tag, title: str, seen_anchors: set[str]) -> str:
    """Resolve a stable section anchor from heading/article/section id or slugified title."""
    anchor = heading.get("id")
    if not anchor:
        parent = heading.find_parent(["article", "section"])
        if parent is not None and parent.get("id"):
            anchor = str(parent.get("id"))
    base = _slugify(str(anchor)) if anchor else _slugify(title)

    candidate = base
    suffix = 2
    while candidate in seen_anchors:
        candidate = f"{base}-{suffix}"
        suffix += 1
    seen_anchors.add(candidate)
    return candidate


def _find_category(heading: Tag, fallback: str) -> str:
    """Resolve a readable category from the enclosing <section id=...> or parent heading."""
    section = heading.find_parent("section")
    if section is not None and section.get("id"):
        return str(section.get("id"))
    return fallback


def parse_html_to_chunks(
    html: str,
    source: str,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
) -> list[ParsedKBChunk]:
    """Parse HTML, strip non-content tags, and chunk verbatim content by headings."""
    soup = BeautifulSoup(html, "html.parser")

    # Strip non-content elements so navigation, scripts, styles, footers, and forms never enter KB
    for tag in soup.find_all(list(_STRIP_TAGS)):
        tag.decompose()

    root = soup.find("main") or soup.find("body") or soup

    sections: list[tuple[Tag, str, str, list[str]]] = []
    current_heading: Tag | None = None
    current_title = ""
    current_category = "general"
    current_paragraphs: list[str] = []

    def _commit_current() -> None:
        if current_heading is not None and current_paragraphs:
            sections.append(
                (current_heading, current_title, current_category, list(current_paragraphs))
            )

    for el in root.find_all(list(_HEADING_TAGS + _CONTENT_TAGS)):
        if el.name in _HEADING_TAGS:
            _commit_current()
            heading_text = _normalize_whitespace(el.get_text(" ", strip=True))
            current_heading = el
            current_title = heading_text
            current_category = _find_category(el, fallback=current_category)
            current_paragraphs = []
        elif el.name in _CONTENT_TAGS:
            # Avoid double-counting a <p> nested inside a <li> or <blockquote>
            if el.find_parent(_CONTENT_TAGS) is not None:
                continue
            text = _normalize_whitespace(el.get_text(" ", strip=True))
            if text and current_heading is not None:
                current_paragraphs.append(text)

    _commit_current()

    parsed: list[ParsedKBChunk] = []
    seen_anchors: set[str] = set()
    for heading_tag, title, category, paragraphs in sections:
        base_anchor = _find_anchor(heading_tag, title, seen_anchors)
        piece_texts = _split_long_paragraphs(paragraphs, max_words=max_words)
        for idx, piece in enumerate(piece_texts, start=1):
            chunk_title = title if len(piece_texts) == 1 else f"{title} (Part {idx})"
            chunk_anchor = base_anchor if idx == 1 else f"{base_anchor}-part-{idx}"
            if idx > 1:
                seen_anchors.add(chunk_anchor)
            parsed.append(
                ParsedKBChunk(
                    title=chunk_title,
                    content=piece,
                    category=category,
                    source=source,
                    section_anchor=chunk_anchor,
                    content_hash=compute_content_hash(chunk_title, piece),
                )
            )

    return parsed


def is_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def fetch_html_from_url(
    url: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
    http_client: httpx.Client | None = None,
) -> str:
    """Fetch HTML from a URL safely with timeout, byte limit, User-Agent, and robots.txt check."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    headers = {"User-Agent": user_agent}

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout, headers=headers, follow_redirects=True)
    try:
        # 1. Respect robots.txt
        try:
            robots_resp = client.get(robots_url, headers=headers, timeout=timeout)
            if robots_resp.status_code == 200:
                rp = RobotFileParser()
                rp.parse(robots_resp.text.splitlines())
                if not rp.can_fetch(user_agent, url):
                    raise RobotsDisallowedError(
                        f"robots.txt at {robots_url} disallows '{user_agent}' from fetching {url}"
                    )
        except httpx.HTTPError:
            # If robots.txt cannot be reached, proceed cautiously per standard RFC 9309 defaults
            pass

        # 2. Stream target HTML while enforcing max_bytes
        chunks: list[bytes] = []
        total = 0
        with client.stream("GET", url, headers=headers, timeout=timeout) as resp:
            resp.raise_for_status()
            for part in resp.iter_bytes():
                total += len(part)
                if total > max_bytes:
                    raise ContentTooLargeError(
                        f"Response from {url} exceeded limit of {max_bytes} bytes."
                    )
                chunks.append(part)
            encoding = resp.encoding or "utf-8"

        return b"".join(chunks).decode(encoding, errors="replace")
    finally:
        if own_client:
            client.close()


def load_html_source(
    source: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
    http_client: httpx.Client | None = None,
) -> str:
    """Load raw HTML from a local file path or an HTTP(S) URL."""
    if is_url(source):
        return fetch_html_from_url(
            source,
            timeout=timeout,
            max_bytes=max_bytes,
            user_agent=user_agent,
            http_client=http_client,
        )

    path = Path(source)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"KB source file not found: {path}")
    return path.read_text(encoding="utf-8")


def _strip_missing_flag(category: str | None) -> str:
    if not category:
        return "general"
    return category.replace(f" {MISSING_FLAG}", "").replace(MISSING_FLAG, "").strip() or "general"


def _add_missing_flag(category: str | None) -> str:
    base = _strip_missing_flag(category)
    return f"{base} {MISSING_FLAG}"


def import_kb_from_html(
    session: Session,
    html: str,
    source: str,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
) -> KBImportSummary:
    """Import/re-import parsed HTML chunks into kb_entries following all safety rules."""
    chunks = parse_html_to_chunks(html, source=source, max_words=max_words)
    summary = KBImportSummary(source=source)

    existing_rows = (
        session.execute(select(KBEntry).where(KBEntry.source == source)).scalars().all()
    )
    by_anchor: dict[str, KBEntry] = {
        row.section_anchor: row for row in existing_rows if row.section_anchor
    }
    seen_anchors: set[str] = set()

    for chunk in chunks:
        seen_anchors.add(chunk.section_anchor)
        existing = by_anchor.get(chunk.section_anchor)

        # Case 1: New section -> insert as pending_review + active=False
        if existing is None:
            new_entry = KBEntry(
                title=chunk.title,
                content=chunk.content,
                category=chunk.category,
                source=source,
                section_anchor=chunk.section_anchor,
                content_hash=chunk.content_hash,
                imported_at=_utcnow(),
                review_status="pending_review",
                active=False,
            )
            session.add(new_entry)
            session.flush()
            by_anchor[chunk.section_anchor] = new_entry
            summary.added.append(new_entry.id)
            continue

        # Clear missing flag if a previously missing section reappeared
        if existing.category and MISSING_FLAG in existing.category:
            existing.category = _strip_missing_flag(existing.category)

        # Case 2: Unchanged content_hash -> skip
        if existing.content_hash == chunk.content_hash:
            summary.skipped.append(existing.id)
            continue

        # Case 3: Changed content!
        if existing.review_status == "approved":
            # NEVER silently overwrite an approved (potentially human-edited) entry.
            # Instead, create a separate pending_review candidate revision (deduplicated by hash).
            rev_anchor = f"{chunk.section_anchor}{UPDATE_ANCHOR_MARKER}{chunk.content_hash[:8]}"
            existing_rev = by_anchor.get(rev_anchor)
            if existing_rev is not None:
                summary.skipped.append(existing_rev.id)
                continue

            revision = KBEntry(
                title=f"[Updated] {chunk.title}",
                content=chunk.content,
                category=chunk.category,
                source=source,
                section_anchor=rev_anchor,
                content_hash=chunk.content_hash,
                imported_at=_utcnow(),
                review_status="pending_review",
                active=False,
            )
            session.add(revision)
            session.flush()
            by_anchor[rev_anchor] = revision
            summary.pending_revisions_for_approved.append(revision.id)
        else:
            # Entry is still pending_review or rejected -> safe to update in place for review
            existing.title = chunk.title
            existing.content = chunk.content
            existing.category = chunk.category
            existing.content_hash = chunk.content_hash
            existing.imported_at = _utcnow()
            existing.review_status = "pending_review"
            existing.active = False
            summary.updated.append(existing.id)

    # Case 4: Missing sections -> flag, NEVER delete!
    for row in existing_rows:
        anchor = row.section_anchor or ""
        if UPDATE_ANCHOR_MARKER in anchor:
            continue
        if anchor and anchor not in seen_anchors:
            row.category = _add_missing_flag(row.category)
            summary.flagged_missing.append(row.id)

    session.commit()
    return summary


def import_kb_from_source(
    session: Session,
    source: str | None = None,
    settings: Settings | None = None,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
    http_client: httpx.Client | None = None,
) -> KBImportSummary:
    """Load HTML from KB_SOURCE (file or URL) and import it into kb_entries."""
    active_settings = settings or get_settings()
    target_source = (source or active_settings.kb_source).strip()
    html = load_html_source(target_source, http_client=http_client)
    return import_kb_from_html(session=session, html=html, source=target_source, max_words=max_words)


if __name__ == "__main__":
    from app.db.session import SessionLocal, init_db

    init_db()
    with SessionLocal() as db:
        result = import_kb_from_source(db)
    print(
        f"KB import complete for {result.source}: "
        f"added={len(result.added)}, updated={len(result.updated)}, "
        f"pending_revisions={len(result.pending_revisions_for_approved)}, "
        f"skipped={len(result.skipped)}, flagged_missing={len(result.flagged_missing)}"
    )

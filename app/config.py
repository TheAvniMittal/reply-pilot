"""Application configuration loaded from .env and config/company_profile.yaml.

Security note:
- Secret fields use repr=False so printing or logging Settings never reveals them.
- contact_email is injected from GMAIL_ADDRESS in .env rather than hardcoded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "reply_pilot.db"


class Settings(BaseSettings):
    """Runtime settings read from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets (repr=False prevents accidental printing in tracebacks or logs)
    database_url: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)
    gmail_app_password: str = Field(default="", repr=False)

    # Non-secret configuration
    groq_model: str = "openai/gpt-oss-120b"
    gmail_address: str = ""
    send_mode: Literal["simulated", "smtp"] = "simulated"
    demo_mode: bool = True
    allowed_recipients: str = ""
    ingest_allowed_senders: str = ""
    kb_source: str = "data/sample_company_site.html"
    company_profile_path: str = "config/company_profile.yaml"

    @property
    def is_postgres(self) -> bool:
        """True when DATABASE_URL points to PostgreSQL (Neon)."""
        url = self.database_url.strip().lower()
        return url.startswith("postgres://") or url.startswith("postgresql")

    @property
    def sqlalchemy_database_url(self) -> str:
        """Return a SQLAlchemy-ready URL (Neon psycopg3 or local SQLite fallback)."""
        raw = self.database_url.strip()
        if not raw:
            # Ensure data/ exists before SQLite opens the file
            DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"

        # Normalize standard Neon URLs to use the psycopg (v3) SQLAlchemy driver
        if raw.startswith("postgres://"):
            return "postgresql+psycopg://" + raw[len("postgres://") :]
        if raw.startswith("postgresql://"):
            return "postgresql+psycopg://" + raw[len("postgresql://") :]
        return raw

    @property
    def allowed_recipients_list(self) -> list[str]:
        """Normalized lowercase list of recipient emails permitted when DEMO_MODE=true."""
        return [
            item.strip().lower()
            for item in self.allowed_recipients.split(",")
            if item.strip()
        ]

    @property
    def ingest_allowed_senders_list(self) -> list[str]:
        """Normalized lowercase list of sender emails accepted by IMAP ingestion."""
        return [
            item.strip().lower()
            for item in self.ingest_allowed_senders.split(",")
            if item.strip()
        ]


class ToneConfig(BaseModel):
    """Reply tone and safety guardrails loaded from company_profile.yaml."""

    style: str
    max_words: int = 150
    no_pricing: bool = True
    no_promises: bool = True
    no_meeting_confirmations: bool = True
    no_calendar_link: bool = True
    scheduling_guidance: str


class CompanyProfile(BaseModel):
    """Fictional company identity loaded from YAML + contact_email from .env."""

    company_name: str
    sign_off: str
    contact_email: str
    services: list[str]
    tone: ToneConfig


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def load_company_profile(settings: Settings | None = None) -> CompanyProfile:
    """Load config/company_profile.yaml and attach contact_email from .env."""
    active_settings = settings or get_settings()
    profile_path = Path(active_settings.company_profile_path)
    if not profile_path.is_absolute():
        profile_path = PROJECT_ROOT / profile_path

    raw_data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    raw_data["contact_email"] = active_settings.gmail_address
    return CompanyProfile(**raw_data)

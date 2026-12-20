"""SQLAlchemy engine and session management (Neon PostgreSQL + SQLite fallback)."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db.models import Base


def build_engine(settings: Settings | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for Neon PostgreSQL or SQLite fallback.

    - Neon PostgreSQL: uses pool_pre_ping=True (handles idle/autosuspended connections)
      and sslmode=require.
    - SQLite fallback: disables single-thread check so FastAPI / tests can share connections.
    """
    active_settings = settings or get_settings()
    url = active_settings.sqlalchemy_database_url

    if active_settings.is_postgres:
        return create_engine(
            url,
            pool_pre_ping=True,
            connect_args={"sslmode": "require"},
        )

    return create_engine(
        url,
        connect_args={"check_same_thread": False},
    )


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create all tables defined on Base if they do not already exist."""
    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session and closes it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

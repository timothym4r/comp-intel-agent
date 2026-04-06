"""Database engine and session helpers."""

from __future__ import annotations

import logging

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


def get_engine(settings: Settings | None = None) -> Engine:
    """Create the configured SQLAlchemy engine."""
    resolved_settings = settings or get_settings()
    connect_args = {"check_same_thread": False} if resolved_settings.sqlite_url.startswith("sqlite") else {}
    engine = create_engine(resolved_settings.sqlite_url, connect_args=connect_args, future=True)

    if resolved_settings.sqlite_url.startswith("sqlite"):
        _configure_sqlite_engine(engine)
    return engine


def get_session_factory(settings: Settings | None = None) -> sessionmaker[Session]:
    """Return the configured SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(settings),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )


def _configure_sqlite_engine(engine: Engine) -> None:
    """Apply SQLite pragmas for safer local persistence."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
        except Exception as exc:
            logger.warning(
                "Could not enable SQLite WAL mode; continuing with default journal mode",
                extra={"error": str(exc)},
            )
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

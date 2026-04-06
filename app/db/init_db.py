"""Schema initialization utilities."""

from __future__ import annotations

import logging

from app.core.config import Settings, get_settings
from app.db.schema import Base
from app.db.session import get_engine

logger = logging.getLogger(__name__)


def initialize_database(settings: Settings | None = None) -> None:
    """Create all configured database tables and indexes."""
    resolved_settings = settings or get_settings()
    engine = get_engine(resolved_settings)
    Base.metadata.create_all(bind=engine)
    logger.info(
        "Initialized SQLite schema",
        extra={
            "sqlite_url": resolved_settings.sqlite_url,
        },
    )


if __name__ == "__main__":
    from app.core.logging import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level)
    initialize_database(settings)

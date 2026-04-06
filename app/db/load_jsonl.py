"""CLI utilities to load JSONL outputs into SQLite."""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.repository import CompetitiveIntelRepository

logger = logging.getLogger(__name__)


def main() -> None:
    """Initialize SQLite and load chunk/extraction JSONL files."""
    settings = get_settings()
    configure_logging(settings.log_level)

    repository = CompetitiveIntelRepository(settings=settings)
    repository.initialize()
    chunk_rows = repository.load_chunks_jsonl()
    insight_rows = repository.load_extractions_jsonl()

    logger.info(
        "Completed JSONL database load",
        extra={
            "sqlite_url": settings.sqlite_url,
            "chunk_rows_loaded": chunk_rows,
            "insight_rows_loaded": insight_rows,
        },
    )


if __name__ == "__main__":
    main()

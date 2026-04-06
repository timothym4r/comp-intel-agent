"""CLI runner for the ingestion pipeline."""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ingestion.service import IngestionService

logger = logging.getLogger(__name__)


def main() -> None:
    """Run local PDF ingestion."""
    settings = get_settings()
    configure_logging(settings.log_level)

    result = IngestionService(settings=settings).ingest()
    logger.info(
        "Ingestion runner finished",
        extra={
            "processed_files": result.processed_files,
            "failed_files": result.failed_files,
            "chunk_count": result.chunk_count,
            "output_path": result.output_path,
        },
    )


if __name__ == "__main__":
    main()

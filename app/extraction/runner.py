"""CLI runner for structured extraction."""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.extraction.service import ExtractionService

logger = logging.getLogger(__name__)


def main() -> None:
    """Run extraction over the ingested chunk JSONL."""
    settings = get_settings()
    configure_logging(settings.log_level)

    result = ExtractionService(settings=settings).extract_jsonl()
    logger.info(
        "Extraction runner finished",
        extra={
            "input_chunk_count": result.input_chunk_count,
            "output_record_count": result.output_record_count,
            "failed_chunk_count": result.failed_chunk_count,
            "output_path": result.output_path,
        },
    )


if __name__ == "__main__":
    main()

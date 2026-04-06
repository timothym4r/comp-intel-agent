"""CLI runner for vector indexing."""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.retrieval.indexer import ChunkIndexer

logger = logging.getLogger(__name__)


def main() -> None:
    """Index chunk JSONL into ChromaDB."""
    settings = get_settings()
    configure_logging(settings.log_level)

    result = ChunkIndexer(settings=settings).index_chunks()
    logger.info(
        "Index runner finished",
        extra={
            "input_chunk_count": result.input_chunk_count,
            "indexed_chunk_count": result.indexed_chunk_count,
            "failed_chunk_count": result.failed_chunk_count,
            "collection_name": result.collection_name,
        },
    )


if __name__ == "__main__":
    main()

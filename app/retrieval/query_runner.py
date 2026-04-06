"""CLI runner for sample retrieval queries."""

from __future__ import annotations

import json
import logging
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.retrieval.retriever import ChunkRetriever

logger = logging.getLogger(__name__)


def main() -> None:
    """Run a simple retrieval query from the command line."""
    settings = get_settings()
    configure_logging(settings.log_level)

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m app.retrieval.query_runner '<query>' [top_k]")

    query_text = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else settings.retrieval_default_top_k
    matches = ChunkRetriever(settings=settings).retrieve(query_text=query_text, top_k=top_k)

    for match in matches:
        print(json.dumps(match.model_dump(), ensure_ascii=True))

    logger.info(
        "Query runner finished",
        extra={
            "query_text": query_text,
            "top_k": top_k,
            "match_count": len(matches),
        },
    )


if __name__ == "__main__":
    main()

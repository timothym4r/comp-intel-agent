"""CLI runner for grounded RAG queries."""

from __future__ import annotations

import json
import logging
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.rag_service import RagService

logger = logging.getLogger(__name__)


def main() -> None:
    """Run a sample grounded RAG query from the command line."""
    settings = get_settings()
    configure_logging(settings.log_level)

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m app.services.rag_runner '<question>' [top_k]")

    question = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else settings.retrieval_default_top_k
    response = RagService(settings=settings).answer_question(question, top_k=top_k)
    print(json.dumps(response.model_dump(), ensure_ascii=True))

    logger.info(
        "RAG runner finished",
        extra={
            "question": question,
            "top_k": top_k,
            "retrieved_chunk_count": len(response.retrieved_chunks),
            "citation_count": len(response.citations),
            "uncertainty_flag": response.uncertainty_flag,
        },
    )


if __name__ == "__main__":
    main()

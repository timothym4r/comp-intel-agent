"""CLI runner for NL-to-SQL queries."""

from __future__ import annotations

import json
import logging
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.nl_sql.service import NaturalLanguageSqlService

logger = logging.getLogger(__name__)


def main() -> None:
    """Run a natural-language query against SQLite."""
    settings = get_settings()
    configure_logging(settings.log_level)

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m app.nl_sql.runner '<question>'")

    question = sys.argv[1]
    response = NaturalLanguageSqlService(settings=settings).answer_question(question)
    print(json.dumps(response.model_dump(), ensure_ascii=True))

    logger.info(
        "NL-to-SQL runner finished",
        extra={
            "question": question,
            "success": response.success,
            "row_count": len(response.rows),
        },
    )


if __name__ == "__main__":
    main()

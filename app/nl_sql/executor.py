"""Read-only execution for validated SQL."""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings, get_settings
from app.db.session import get_engine

logger = logging.getLogger(__name__)


class SqlExecutionError(RuntimeError):
    """Raised when a validated SQL statement cannot be executed."""


class SqlExecutor:
    """Execute validated read-only SQL against SQLite."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_engine(self.settings)

    def execute(self, sql: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute validated SQL and return result rows."""
        resolved_parameters = parameters or {}
        try:
            with self.engine.connect() as connection:
                result = connection.execute(text(sql), resolved_parameters)
                rows = result.mappings().fetchmany(self.settings.nl_sql_max_rows)
        except SQLAlchemyError as exc:
            raise SqlExecutionError("Validated SQL could not be executed") from exc

        serialized_rows = [dict(row) for row in rows]
        logger.info(
            "Executed validated SQL query",
            extra={"row_count": len(serialized_rows), "sql": sql},
        )
        return serialized_rows

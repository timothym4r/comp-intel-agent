"""Grounded natural-language answer formatting for SQL results."""

from __future__ import annotations

from typing import Any


class SqlAnswerer:
    """Build grounded answers strictly from SQL rows."""

    def answer(self, question: str, rows: list[dict[str, Any]]) -> str:
        """Convert SQL output into a compact natural-language answer."""
        if not rows:
            return "I could not answer that from the current SQLite data without guessing."

        if len(rows) == 1 and len(rows[0]) == 1:
            key, value = next(iter(rows[0].items()))
            return f"The query result is {key} = {value}."

        preview_rows = rows[:3]
        fragments = [self._format_row(row) for row in preview_rows]
        if len(rows) == 1:
            return f"Here is the grounded result: {fragments[0]}"
        return f"I found {len(rows)} row(s). Sample results: " + " | ".join(fragments)

    def _format_row(self, row: dict[str, Any]) -> str:
        parts = [f"{key}={self._stringify(value)}" for key, value in row.items()]
        return ", ".join(parts)

    @staticmethod
    def _stringify(value: Any) -> str:
        if isinstance(value, list):
            return "[" + ", ".join(str(item) for item in value) + "]"
        return str(value)

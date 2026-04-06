"""Tests for SQL safety validation."""

from __future__ import annotations

import pytest

from app.nl_sql.validator import SqlValidationError, SqlValidator


def test_sql_validator_allows_single_select_statement() -> None:
    """A qualified read-only SELECT should pass validation."""
    validator = SqlValidator()

    validated_sql = validator.validate(
        "SELECT dc.chunk_id, dc.file_name FROM document_chunks AS dc LIMIT 5"
    )

    assert validated_sql == "SELECT dc.chunk_id, dc.file_name FROM document_chunks AS dc LIMIT 5"


@pytest.mark.parametrize(
    ("sql", "expected_message"),
    [
        ("DELETE FROM document_chunks", "forbidden keyword"),
        ("SELECT * FROM document_chunks; DROP TABLE document_chunks", "Multiple SQL statements"),
        ("SELECT chunk_id FROM document_chunks AS dc", "must be qualified"),
    ],
)
def test_sql_validator_rejects_unsafe_or_unqualified_sql(sql: str, expected_message: str) -> None:
    """Unsafe SQL should fail closed."""
    validator = SqlValidator()

    with pytest.raises(SqlValidationError, match=expected_message):
        validator.validate(sql)

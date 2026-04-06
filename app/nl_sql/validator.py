"""Safety validation for generated SQL."""

from __future__ import annotations

import re


ALLOWED_SCHEMA: dict[str, set[str]] = {
    "document_chunks": {
        "id",
        "chunk_id",
        "file_name",
        "page_number",
        "source_path",
        "image_path",
        "text",
        "created_at",
    },
    "competitor_insights": {
        "id",
        "chunk_id",
        "file_name",
        "page_number",
        "competitor_name",
        "feature_name",
        "price_value",
        "price_currency",
        "pros",
        "cons",
        "evidence_text",
        "confidence",
        "ambiguity_flag",
        "created_at",
    },
}
ALLOWED_FUNCTIONS = {
    "abs",
    "avg",
    "coalesce",
    "count",
    "date",
    "datetime",
    "lower",
    "max",
    "min",
    "round",
    "sum",
    "upper",
}
FORBIDDEN_KEYWORDS_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|CREATE|REPLACE|VACUUM|ANALYZE|TRUNCATE)\b",
    flags=re.IGNORECASE,
)
COMMENT_PATTERN = re.compile(r"(--|/\*|\*/)")
TABLE_REF_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*)?",
    flags=re.IGNORECASE,
)
QUALIFIED_IDENTIFIER_PATTERN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


class SqlValidationError(ValueError):
    """Raised when SQL does not satisfy the service safety constraints."""


class SqlValidator:
    """Validate SQL against read-only and schema constraints."""

    def validate(self, sql: str) -> str:
        """Validate SQL and return a normalized statement."""
        normalized = self._normalize_sql(sql)
        self._validate_statement_shape(normalized)
        alias_to_table = self._validate_table_references(normalized)
        self._validate_identifier_references(normalized, alias_to_table)
        self._reject_unqualified_columns(normalized)
        return normalized

    def _normalize_sql(self, sql: str) -> str:
        normalized = sql.strip()
        if not normalized:
            raise SqlValidationError("Generated SQL is empty")
        if normalized.endswith(";"):
            normalized = normalized[:-1].strip()
        return normalized

    def _validate_statement_shape(self, sql: str) -> None:
        if COMMENT_PATTERN.search(sql):
            raise SqlValidationError("SQL comments are not allowed")
        if ";" in sql:
            raise SqlValidationError("Multiple SQL statements are not allowed")
        if FORBIDDEN_KEYWORDS_PATTERN.search(sql):
            raise SqlValidationError("SQL contains a forbidden keyword")
        if not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.IGNORECASE):
            raise SqlValidationError("Only SELECT statements are allowed")

    def _validate_table_references(self, sql: str) -> dict[str, str]:
        alias_to_table: dict[str, str] = {}
        matches = TABLE_REF_PATTERN.findall(sql)
        if not matches:
            raise SqlValidationError("SQL must reference at least one allowed table")

        for table_name, alias in matches:
            if table_name not in ALLOWED_SCHEMA:
                raise SqlValidationError(f"Table '{table_name}' is not allowed")
            alias_to_table[table_name] = table_name
            if alias:
                alias_to_table[alias] = table_name
        return alias_to_table

    def _validate_identifier_references(self, sql: str, alias_to_table: dict[str, str]) -> None:
        for alias, column in QUALIFIED_IDENTIFIER_PATTERN.findall(sql):
            if alias not in alias_to_table:
                if alias.lower() in ALLOWED_FUNCTIONS:
                    continue
                raise SqlValidationError(f"Unknown table alias '{alias}'")
            table_name = alias_to_table[alias]
            if column not in ALLOWED_SCHEMA[table_name]:
                raise SqlValidationError(f"Column '{column}' is not allowed on table '{table_name}'")

    def _reject_unqualified_columns(self, sql: str) -> None:
        stripped = re.sub(r"'[^']*'", "''", sql)
        for columns in ALLOWED_SCHEMA.values():
            for column_name in columns:
                pattern = re.compile(rf"(?<![.:])\b{re.escape(column_name)}\b(?!\s*\()", flags=re.IGNORECASE)
                for match in pattern.finditer(stripped):
                    prefix = stripped[max(0, match.start() - 4):match.start()].upper()
                    if prefix.endswith("AS "):
                        continue
                    raise SqlValidationError(
                        f"Column '{column_name}' must be qualified with a table alias"
                    )

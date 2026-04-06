"""Natural-language to SQL service."""

from __future__ import annotations

import logging
import re

from app.core.config import Settings, get_settings
from app.nl_sql.answerer import SqlAnswerer
from app.nl_sql.client import OpenAICompatibleSqlClient
from app.nl_sql.executor import SqlExecutionError, SqlExecutor
from app.nl_sql.schemas import NlSqlResponse, SqlQueryPlan
from app.nl_sql.validator import SqlValidationError, SqlValidator

logger = logging.getLogger(__name__)

LIMIT_PATTERN = re.compile(r"\btop\s+(?P<limit>\d+)\b|\blimit\s+(?P<alt_limit>\d+)\b", flags=re.IGNORECASE)
QUOTED_VALUE_PATTERN = re.compile(r"'([^']+)'|\"([^\"]+)\"")
ADVANTAGE_PATTERN = re.compile(r"\b(advantage|advantages|strength|strengths)\b", flags=re.IGNORECASE)
DISADVANTAGE_PATTERN = re.compile(r"\b(disadvantage|disadvantages|weakness|weaknesses)\b", flags=re.IGNORECASE)
COMPETITOR_FILTER_PATTERN = re.compile(
    r"\b(?:for|about|of)\s+(?P<value>[A-Za-z0-9][A-Za-z0-9 ._-]{1,80})$",
    flags=re.IGNORECASE,
)


class NaturalLanguageSqlService:
    """Plan, validate, execute, and answer NL-to-SQL requests."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = OpenAICompatibleSqlClient(self.settings)
        self.validator = SqlValidator()
        self.executor = SqlExecutor(self.settings)
        self.answerer = SqlAnswerer()

    def answer_question(self, question: str) -> NlSqlResponse:
        """Answer a natural-language question using validated SQL."""
        plan = self._plan_query(question)
        if not plan.generated_sql:
            answer = plan.failure_reason or "I could not map that question to the current SQLite schema safely."
            return NlSqlResponse(
                question=question,
                generated_sql=None,
                validated_sql=None,
                rows=[],
                answer=answer,
                success=False,
            )

        try:
            validated_sql = self.validator.validate(plan.generated_sql)
            rows = self.executor.execute(validated_sql, plan.parameters)
            answer = self.answerer.answer(question, rows)
        except SqlValidationError as exc:
            logger.warning(
                "Rejected generated SQL during validation",
                extra={"question": question, "generated_sql": plan.generated_sql, "error": str(exc)},
            )
            return NlSqlResponse(
                question=question,
                generated_sql=plan.generated_sql,
                validated_sql=None,
                rows=[],
                answer=f"I could not execute that safely: {exc}",
                success=False,
            )
        except SqlExecutionError as exc:
            logger.exception(
                "Validated SQL failed during execution",
                extra={"question": question, "validated_sql": plan.generated_sql, "error": str(exc)},
            )
            return NlSqlResponse(
                question=question,
                generated_sql=plan.generated_sql,
                validated_sql=plan.generated_sql,
                rows=[],
                answer="I could not execute the validated SQL against SQLite.",
                success=False,
            )

        logger.info(
            "Completed NL-to-SQL request",
            extra={
                "question": question,
                "generated_sql": plan.generated_sql,
                "validated_sql": validated_sql,
                "row_count": len(rows),
            },
        )
        return NlSqlResponse(
            question=question,
            generated_sql=plan.generated_sql,
            validated_sql=validated_sql,
            rows=rows,
            answer=answer,
            success=True,
        )

    def _plan_query(self, question: str) -> SqlQueryPlan:
        if self.client.is_configured:
            try:
                return self.client.generate_sql(question)
            except Exception as exc:
                logger.exception(
                    "Falling back to rule-based SQL planning",
                    extra={"question": question, "error": str(exc)},
                )
        return self._plan_rule_based(question)

    def _plan_rule_based(self, question: str) -> SqlQueryPlan:
        normalized_question = " ".join(question.split()).strip()
        lowered = normalized_question.lower()
        limit = self._extract_limit(normalized_question)
        competitor_value = self._extract_competitor_filter(normalized_question)

        if "how many" in lowered and "chunk" in lowered:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT COUNT(*) AS result_count "
                    "FROM document_chunks AS dc"
                ),
            )

        if "how many" in lowered and any(token in lowered for token in {"insight", "insights", "record", "records"}):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT COUNT(*) AS result_count "
                    "FROM competitor_insights AS ci"
                ),
            )

        if any(phrase in lowered for phrase in {"list competitors", "which competitors", "show competitors"}):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT DISTINCT ci.competitor_name "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.competitor_name IS NOT NULL "
                    "ORDER BY ci.competitor_name ASC "
                    f"LIMIT {limit}"
                ),
            )

        if any(token in lowered for token in {"price", "pricing", "cost", "costs"}) and competitor_value:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.feature_name, ci.price_value, ci.price_currency, "
                    "ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.price_value IS NOT NULL "
                    "AND LOWER(ci.competitor_name) LIKE LOWER(:competitor_name) "
                    "ORDER BY ci.price_value ASC "
                    f"LIMIT {limit}"
                ),
                parameters={"competitor_name": f"%{competitor_value}%"},
            )

        if any(token in lowered for token in {"price", "pricing", "cost", "costs"}):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.feature_name, ci.price_value, ci.price_currency, "
                    "ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.price_value IS NOT NULL "
                    "ORDER BY ci.competitor_name ASC, ci.price_value ASC "
                    f"LIMIT {limit}"
                ),
            )

        if "feature" in lowered and competitor_value:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.feature_name, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.feature_name IS NOT NULL "
                    "AND LOWER(ci.competitor_name) LIKE LOWER(:competitor_name) "
                    "ORDER BY ci.feature_name ASC "
                    f"LIMIT {limit}"
                ),
                parameters={"competitor_name": f"%{competitor_value}%"},
            )

        if "feature" in lowered:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.feature_name, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.feature_name IS NOT NULL "
                    "ORDER BY ci.competitor_name ASC, ci.feature_name ASC "
                    f"LIMIT {limit}"
                ),
            )

        if DISADVANTAGE_PATTERN.search(lowered) and competitor_value:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.cons AS disadvantages, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.cons IS NOT NULL "
                    "AND LOWER(ci.competitor_name) LIKE LOWER(:competitor_name) "
                    "ORDER BY ci.competitor_name ASC "
                    f"LIMIT {limit}"
                ),
                parameters={"competitor_name": f"%{competitor_value}%"},
            )

        if DISADVANTAGE_PATTERN.search(lowered):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.cons AS disadvantages, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.cons IS NOT NULL "
                    "ORDER BY ci.competitor_name ASC "
                    f"LIMIT {limit}"
                ),
            )

        if ADVANTAGE_PATTERN.search(lowered) and competitor_value:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.pros AS advantages, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.pros IS NOT NULL "
                    "AND LOWER(ci.competitor_name) LIKE LOWER(:competitor_name) "
                    "ORDER BY ci.competitor_name ASC "
                    f"LIMIT {limit}"
                ),
                parameters={"competitor_name": f"%{competitor_value}%"},
            )

        if ADVANTAGE_PATTERN.search(lowered):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.pros AS advantages, ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.pros IS NOT NULL "
                    "ORDER BY ci.competitor_name ASC "
                    f"LIMIT {limit}"
                ),
            )

        if any(phrase in lowered for phrase in {"show chunks", "list chunks", "show document chunks"}):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT dc.chunk_id, dc.file_name, dc.page_number, dc.source_path, dc.image_path "
                    "FROM document_chunks AS dc "
                    "ORDER BY dc.file_name ASC, dc.page_number ASC "
                    f"LIMIT {limit}"
                ),
            )

        if any(phrase in lowered for phrase in {"show documents", "list documents", "which files"}):
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT DISTINCT dc.file_name, dc.source_path "
                    "FROM document_chunks AS dc "
                    "ORDER BY dc.file_name ASC "
                    f"LIMIT {limit}"
                ),
            )

        if "ambiguous" in lowered:
            return SqlQueryPlan(
                generated_sql=(
                    "SELECT ci.competitor_name, ci.feature_name, ci.confidence, ci.ambiguity_flag, "
                    "ci.file_name, ci.page_number, ci.chunk_id "
                    "FROM competitor_insights AS ci "
                    "WHERE ci.ambiguity_flag = 1 "
                    "ORDER BY ci.confidence ASC "
                    f"LIMIT {limit}"
                ),
            )

        return SqlQueryPlan(
            failure_reason="I could not safely translate that question using the current SQLite schema."
        )

    def _extract_limit(self, question: str) -> int:
        match = LIMIT_PATTERN.search(question)
        if not match:
            return self.settings.nl_sql_max_rows
        raw_limit = match.group("limit") or match.group("alt_limit")
        return max(1, min(int(raw_limit), self.settings.nl_sql_max_rows))

    def _extract_competitor_filter(self, question: str) -> str | None:
        quoted_match = QUOTED_VALUE_PATTERN.search(question)
        if quoted_match:
            return (quoted_match.group(1) or quoted_match.group(2) or "").strip() or None

        trailing_match = COMPETITOR_FILTER_PATTERN.search(question.strip(" ?"))
        if not trailing_match:
            return None
        value = trailing_match.group("value").strip()
        if len(value.split()) > 8:
            return None
        return value

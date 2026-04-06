"""Prompt builder for LLM-backed SQL generation."""

from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.nl_sql.schemas import SqlQueryPlan

SCHEMA_DESCRIPTION = """
Allowed SQLite schema:

Table: document_chunks
- id
- chunk_id
- file_name
- page_number
- source_path
- image_path
- text
- created_at

Table: competitor_insights
- id
- chunk_id
- file_name
- page_number
- competitor_name
- feature_name
- price_value
- price_currency
- pros
- cons
- evidence_text
- confidence
- ambiguity_flag
- created_at

Notes:
- price is represented by the pair price_value + price_currency
- advantages are stored in pros
- disadvantages are stored in cons

Rules:
- Generate exactly one read-only SQL statement.
- Use only SELECT or WITH ... SELECT.
- Use only the two allowed tables above.
- Qualify every column reference with a table alias.
- Do not use INSERT, UPDATE, DELETE, DROP, ALTER, ATTACH, PRAGMA, or multiple statements.
- If the question cannot be answered from this schema, return null SQL with a short failure reason.
""".strip()


SQL_GENERATION_SYSTEM_PROMPT = """
You translate natural-language questions into safe SQLite SELECT queries.
""".strip()


def build_sql_output_parser() -> PydanticOutputParser[SqlQueryPlan]:
    """Return the LangChain parser for SQL generation output."""
    return PydanticOutputParser(pydantic_object=SqlQueryPlan)


def build_sql_prompt_template() -> ChatPromptTemplate:
    """Return the LangChain chat prompt used for SQL generation."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SQL_GENERATION_SYSTEM_PROMPT),
            (
                "human",
                """
{schema_description}

Default row limit:
- Add LIMIT {max_rows} unless the question explicitly asks for a smaller limit.

Format instructions:
{format_instructions}

Question:
{question}
                """.strip(),
            ),
        ]
    )


def build_sql_prompt_input(question: str, max_rows: int, format_instructions: str) -> dict[str, str | int]:
    """Build LangChain prompt variables for NL-to-SQL generation."""
    return {
        "schema_description": SCHEMA_DESCRIPTION,
        "max_rows": max_rows,
        "question": question,
        "format_instructions": format_instructions,
    }

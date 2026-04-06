"""Prompt templates for multimodal extraction."""

from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.ingestion.models import ChunkRecord
from app.extraction.schemas import LlmExtractionResponse


EXTRACTION_SYSTEM_PROMPT = """
You extract grounded competitive intelligence from a single document chunk.

Rules:
- Return JSON only.
- You may use the page image as supporting context when available.
- Never fabricate values.
- Only extract values directly supported by the provided chunk text.
- evidence_text must be an exact substring copied from the chunk text.
- If evidence is weak or ambiguous, leave uncertain fields null and set ambiguity_flag=true.
- Output zero or more records in the shape {"records": [...]}.
- Preserve nullable values as null rather than guessing.
- confidence must be between 0 and 1.
- pros and cons must be arrays of strings or null, never bare strings.
""".strip()


def build_extraction_output_parser() -> PydanticOutputParser[LlmExtractionResponse]:
    """Return the LangChain parser for validated extraction output."""
    return PydanticOutputParser(pydantic_object=LlmExtractionResponse)


def build_extraction_prompt_template() -> ChatPromptTemplate:
    """Return the LangChain chat prompt used for extraction."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACTION_SYSTEM_PROMPT),
            (
                "human",
                """
Extract up to {max_records} competitive intelligence records from this chunk.

Chunk provenance:
- file_name: {file_name}
- page_number: {page_number}
- chunk_id: {chunk_id}
- source_path: {source_path}
- image_path: {image_path}

Important grounding requirements:
- All extracted facts must be supported by the chunk text below.
- evidence_text must be copied exactly from the chunk text.
- Use the page image only to improve interpretation of layout or associations on the same page.
- If the chunk is not about competitor pricing/features/pros/cons, return {{"records": []}}.

Format instructions:
{format_instructions}

Chunk text:
\"\"\"
{chunk_text}
\"\"\"
                """.strip(),
            ),
        ]
    )


def build_extraction_prompt_input(
    chunk: ChunkRecord,
    *,
    max_records: int,
    format_instructions: str,
) -> dict[str, str | int | None]:
    """Build LangChain prompt variables for a single chunk."""
    return {
        "max_records": max_records,
        "file_name": chunk.file_name,
        "page_number": chunk.page_number,
        "chunk_id": chunk.chunk_id,
        "source_path": chunk.source_path,
        "image_path": chunk.image_path,
        "chunk_text": chunk.text,
        "format_instructions": format_instructions,
    }

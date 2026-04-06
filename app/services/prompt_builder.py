"""Prompt construction for grounded RAG answers."""

from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.retrieval.schemas import RetrievedChunk
from app.services.rag_schemas import RagLlmResponse


RAG_SYSTEM_PROMPT = """
You answer questions using only the retrieved document chunks provided to you.

Rules:
- Do not use outside knowledge.
- Do not invent facts.
- Do not introduce information not supported by the retrieved text.
- Do not generalize beyond what the text states.
- If a statement is an interpretation or recommendation, make that explicit with phrasing like "the report suggests" or "the document indicates".
- Prefer quoting or closely paraphrasing key points from the source.
- If the question asks for trends, prioritize:
  - changes over time
  - comparative statements
  - growth or decline indicators
- If the retrieved context is insufficient, say so clearly.
- If the retrieved context only partially supports the answer, set uncertainty_flag=true.
- If the retrieved context does not clearly support a claim, omit it.
- Prefer concise, direct answers.
- Return JSON only with keys:
  - answer
  - uncertainty_flag
  - used_chunk_ids
- used_chunk_ids must only contain chunk IDs from the provided context.
""".strip()


def build_rag_output_parser() -> PydanticOutputParser[RagLlmResponse]:
    """Return the LangChain parser for grounded RAG answers."""
    return PydanticOutputParser(pydantic_object=RagLlmResponse)


def build_rag_prompt_template() -> ChatPromptTemplate:
    """Return the LangChain chat prompt used for grounded RAG."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            (
                "human",
                """
Question:
{question}

Format instructions:
{format_instructions}

Retrieved context:
{context}
                """.strip(),
            ),
        ]
    )


def build_rag_context(chunks: list[RetrievedChunk]) -> str:
    """Build the grounded context block for answer generation."""
    chunk_sections = []
    for chunk in chunks:
        chunk_sections.append(
            "\n".join(
                [
                    f"chunk_id: {chunk.chunk_id}",
                    f"file_name: {chunk.file_name}",
                    f"page_number: {chunk.page_number}",
                    f"source_path: {chunk.source_path}",
                    f"image_path: {chunk.image_path}",
                    "text:",
                    chunk.text,
                ]
            )
        )

    return "\n\n---\n\n".join(chunk_sections)

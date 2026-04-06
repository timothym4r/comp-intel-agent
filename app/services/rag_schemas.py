"""Schemas for RAG question answering."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.retrieval.schemas import RetrievedChunk


class ChunkCitation(BaseModel):
    """Citation metadata for a retrieved chunk."""

    chunk_id: str
    file_name: str
    page_number: int = Field(ge=1)
    source_path: str
    image_path: str | None = None


class RagQueryResponse(BaseModel):
    """Grounded RAG response."""

    question: str
    answer: str
    uncertainty_flag: bool
    retrieved_chunks: list[RetrievedChunk]
    citations: list[ChunkCitation]


class RagLlmResponse(BaseModel):
    """Structured response from an LLM answer synthesizer."""

    answer: str = Field(min_length=1)
    uncertainty_flag: bool
    used_chunk_ids: list[str] = Field(default_factory=list)

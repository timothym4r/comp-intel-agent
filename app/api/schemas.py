"""Pydantic request and response models for the FastAPI layer."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.nl_sql.schemas import NlSqlResponse
from app.services.ask_router import AskMode
from app.services.rag_schemas import RagQueryResponse


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str
    environment: str


class IngestRequest(BaseModel):
    """Request body for ingestion."""


class IngestResponse(BaseModel):
    """Response body for ingestion."""

    processed_files: int = Field(ge=0)
    failed_files: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    output_path: str


class ExtractRequest(BaseModel):
    """Request body for extraction."""

    input_path: str | None = None
    output_path: str | None = None


class ExtractResponse(BaseModel):
    """Response body for extraction."""

    input_chunk_count: int = Field(ge=0)
    output_record_count: int = Field(ge=0)
    failed_chunk_count: int = Field(ge=0)
    output_path: str


class IndexRequest(BaseModel):
    """Request body for vector indexing."""

    input_path: str | None = None


class IndexResponse(BaseModel):
    """Response body for vector indexing."""

    input_chunk_count: int = Field(ge=0)
    indexed_chunk_count: int = Field(ge=0)
    failed_chunk_count: int = Field(ge=0)
    collection_name: str


class AskRagRequest(BaseModel):
    """Request body for grounded RAG questions."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskSqlRequest(BaseModel):
    """Request body for NL-to-SQL questions."""

    question: str = Field(min_length=1)


class AskRequest(BaseModel):
    """Request body for unified ask routing."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    """Response body for the unified ask endpoint."""

    question: str
    selected_mode: AskMode
    routing_confidence: float = Field(ge=0.0, le=1.0)
    routing_reason: str
    clarification_suggested: bool = False
    answer: str
    rag_response: RagQueryResponse | None = None
    sql_response: NlSqlResponse | None = None

"""Pipeline operation endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.api.dependencies import get_service_container
from app.api.schemas import ExtractRequest, ExtractResponse, IndexRequest, IndexResponse, IngestRequest, IngestResponse
from app.services.container import ServiceContainer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["pipeline"])


@router.post("/ingest", response_model=IngestResponse, summary="Run document ingestion")
def ingest_documents(
    payload: IngestRequest | None = None,
    services: ServiceContainer = Depends(get_service_container),
) -> IngestResponse:
    """Run the ingestion pipeline over the configured raw PDF and Markdown documents."""
    del payload
    result = services.ingestion.ingest()
    logger.info(
        "Handled ingest API request",
        extra={
            "processed_files": result.processed_files,
            "failed_files": result.failed_files,
            "chunk_count": result.chunk_count,
        },
    )
    return IngestResponse(
        processed_files=result.processed_files,
        failed_files=result.failed_files,
        chunk_count=result.chunk_count,
        output_path=result.output_path,
    )


@router.post("/extract", response_model=ExtractResponse, summary="Run structured extraction")
def extract_records(
    payload: ExtractRequest | None = None,
    services: ServiceContainer = Depends(get_service_container),
) -> ExtractResponse:
    """Run extraction over chunk JSONL."""
    resolved_payload = payload or ExtractRequest()
    result = services.extraction.extract_jsonl(
        input_path=resolved_payload.input_path,
        output_path=resolved_payload.output_path,
    )
    logger.info(
        "Handled extract API request",
        extra={
            "input_chunk_count": result.input_chunk_count,
            "output_record_count": result.output_record_count,
            "failed_chunk_count": result.failed_chunk_count,
        },
    )
    return ExtractResponse(
        input_chunk_count=result.input_chunk_count,
        output_record_count=result.output_record_count,
        failed_chunk_count=result.failed_chunk_count,
        output_path=result.output_path,
    )


@router.post("/index", response_model=IndexResponse, summary="Index chunks into ChromaDB")
def index_chunks(
    payload: IndexRequest | None = None,
    services: ServiceContainer = Depends(get_service_container),
) -> IndexResponse:
    """Run vector indexing over chunk JSONL."""
    resolved_payload = payload or IndexRequest()
    result = services.indexer.index_chunks(input_path=resolved_payload.input_path)
    logger.info(
        "Handled index API request",
        extra={
            "input_chunk_count": result.input_chunk_count,
            "indexed_chunk_count": result.indexed_chunk_count,
            "failed_chunk_count": result.failed_chunk_count,
            "collection_name": result.collection_name,
        },
    )
    return IndexResponse(
        input_chunk_count=result.input_chunk_count,
        indexed_chunk_count=result.indexed_chunk_count,
        failed_chunk_count=result.failed_chunk_count,
        collection_name=result.collection_name,
    )

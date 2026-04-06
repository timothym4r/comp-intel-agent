"""Question-answering endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.api.dependencies import get_service_container
from app.api.schemas import AskRagRequest, AskRequest, AskResponse, AskSqlRequest
from app.services.ask_router import AskRouter
from app.services.container import ServiceContainer
from app.services.rag_schemas import RagQueryResponse
from app.nl_sql.schemas import NlSqlResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["qa"])


@router.post("/ask_rag", response_model=RagQueryResponse, summary="Answer with grounded RAG")
def ask_rag(
    payload: AskRagRequest,
    services: ServiceContainer = Depends(get_service_container),
) -> RagQueryResponse:
    """Answer a question using retrieval-augmented generation."""
    response = services.rag.answer_question(payload.question, top_k=payload.top_k)
    logger.info(
        "Handled ask_rag API request",
        extra={
            "question": payload.question,
            "top_k": payload.top_k,
            "uncertainty_flag": response.uncertainty_flag,
            "retrieved_chunk_count": len(response.retrieved_chunks),
        },
    )
    return response


@router.post("/ask_sql", response_model=NlSqlResponse, summary="Answer with NL-to-SQL")
def ask_sql(
    payload: AskSqlRequest,
    services: ServiceContainer = Depends(get_service_container),
) -> NlSqlResponse:
    """Answer a question using validated read-only SQL."""
    response = services.nl_sql.answer_question(payload.question)
    logger.info(
        "Handled ask_sql API request",
        extra={
            "question": payload.question,
            "success": response.success,
            "row_count": len(response.rows),
        },
    )
    return response


@router.post("/ask", response_model=AskResponse, summary="Route a question to RAG or SQL")
def ask(
    payload: AskRequest,
    services: ServiceContainer = Depends(get_service_container),
) -> AskResponse:
    """Route a question to the most appropriate answer path."""
    router = AskRouter()
    decision = router.route(payload.question)

    if decision.selected_mode == "sql":
        sql_response = services.nl_sql.answer_question(payload.question)
        return AskResponse(
            question=payload.question,
            selected_mode=decision.selected_mode,
            routing_confidence=decision.confidence,
            routing_reason=decision.reason,
            clarification_suggested=decision.clarification_suggested,
            answer=sql_response.answer,
            sql_response=sql_response,
        )

    rag_response = services.rag.answer_question(payload.question, top_k=payload.top_k)
    return AskResponse(
        question=payload.question,
        selected_mode=decision.selected_mode,
        routing_confidence=decision.confidence,
        routing_reason=decision.reason,
        clarification_suggested=decision.clarification_suggested,
        answer=rag_response.answer,
        rag_response=rag_response,
    )

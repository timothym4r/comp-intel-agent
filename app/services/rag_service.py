"""Grounded RAG service."""

from __future__ import annotations

import logging

from app.core.config import Settings, get_settings
from app.retrieval.retriever import ChunkRetriever
from app.retrieval.schemas import RetrievedChunk
from app.services.answer_synthesizer import ExtractiveAnswerSynthesizer, OpenAICompatibleAnswerClient
from app.services.rag_schemas import ChunkCitation, RagQueryResponse

logger = logging.getLogger(__name__)


class RagService:
    """Answer grounded questions using retrieved chunks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.retriever = ChunkRetriever(settings=self.settings)
        self.answer_client = OpenAICompatibleAnswerClient(self.settings)
        self.fallback_synthesizer = ExtractiveAnswerSynthesizer()

    def answer_question(self, question: str, top_k: int | None = None) -> RagQueryResponse:
        """Retrieve supporting chunks and synthesize a grounded answer."""
        retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)
        if not retrieved_chunks:
            return RagQueryResponse(
                question=question,
                answer="I could not find relevant grounded context for this question.",
                uncertainty_flag=True,
                retrieved_chunks=[],
                citations=[],
            )

        try:
            if self.answer_client.is_configured:
                synthesis = self.answer_client.answer(question, retrieved_chunks)
            else:
                synthesis = self.fallback_synthesizer.answer(question, retrieved_chunks)
        except Exception as exc:
            logger.exception(
                "Falling back to extractive answer synthesis",
                extra={
                    "question": question,
                    "error": str(exc),
                    "retrieved_chunk_count": len(retrieved_chunks),
                },
            )
            synthesis = self.fallback_synthesizer.answer(question, retrieved_chunks)

        citations = self._build_citations(retrieved_chunks, synthesis.used_chunk_ids)
        logger.info(
            "Completed grounded RAG answer",
            extra={
                "question": question,
                "retrieved_chunk_count": len(retrieved_chunks),
                "citation_count": len(citations),
                "uncertainty_flag": synthesis.uncertainty_flag,
            },
        )
        return RagQueryResponse(
            question=question,
            answer=synthesis.answer,
            uncertainty_flag=synthesis.uncertainty_flag,
            retrieved_chunks=retrieved_chunks,
            citations=citations,
        )

    @staticmethod
    def _build_citations(chunks: list[RetrievedChunk], used_chunk_ids: list[str]) -> list[ChunkCitation]:
        selected_chunks: list[RetrievedChunk]
        if used_chunk_ids:
            selected_chunks = [chunk for chunk in chunks if chunk.chunk_id in set(used_chunk_ids)]
        else:
            selected_chunks = chunks

        return [
            ChunkCitation(
                chunk_id=chunk.chunk_id,
                file_name=chunk.file_name,
                page_number=chunk.page_number,
                source_path=chunk.source_path,
                image_path=chunk.image_path,
            )
            for chunk in selected_chunks
        ]

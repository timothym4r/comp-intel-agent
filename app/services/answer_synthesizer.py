"""Answer synthesis for grounded RAG."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.core.langchain_utils import langchain_messages_to_openai
from app.retrieval.schemas import RetrievedChunk
from app.services.prompt_builder import build_rag_context, build_rag_output_parser, build_rag_prompt_template
from app.services.rag_schemas import RagLlmResponse

logger = logging.getLogger(__name__)

WORD_PATTERN = re.compile(r"\b[a-z0-9]{2,}\b", flags=re.IGNORECASE)
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


class OpenAICompatibleAnswerClient:
    """OpenAI-compatible client for grounded answer synthesis."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.prompt_template = build_rag_prompt_template()
        self.output_parser = build_rag_output_parser()
        self.chain = (
            RunnableLambda(self._build_request_context)
            | RunnableLambda(self._post_chat_completion)
            | RunnableLambda(self._parse_response)
        )

    @property
    def is_configured(self) -> bool:
        return all(
            [
                self.settings.rag_base_url,
                self.settings.rag_api_key,
                self.settings.rag_model,
            ]
        )

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> RagLlmResponse:
        """Generate a grounded answer with an OpenAI-compatible chat API."""
        if not self.is_configured:
            raise RuntimeError("RAG answer client is not configured")
        return self.chain.invoke({"question": question, "chunks": chunks})

    def _build_request_context(self, context: dict[str, Any]) -> dict[str, Any]:
        question = context["question"]
        chunks = context["chunks"]
        prompt_value = self.prompt_template.invoke(
            {
                "question": question,
                "context": build_rag_context(chunks),
                "format_instructions": self.output_parser.get_format_instructions(),
            }
        )
        return {
            "question": question,
            "chunks": chunks,
            "messages": langchain_messages_to_openai(prompt_value.to_messages()),
        }

    def _post_chat_completion(self, context: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.settings.rag_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.rag_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": context["messages"],
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                f"{self.settings.rag_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()

        logger.info(
            "Generated RAG answer with LangChain-orchestrated prompt",
            extra={
                "question": context["question"],
                "retrieved_chunk_count": len(context["chunks"]),
            },
        )
        return {"response": response.json()}

    def _parse_response(self, context: dict[str, Any]) -> RagLlmResponse:
        content = context["response"]["choices"][0]["message"]["content"]
        return self.output_parser.parse(content)


class ExtractiveAnswerSynthesizer:
    """Deterministic fallback answer synthesizer using retrieved text only."""

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> RagLlmResponse:
        """Build a grounded answer from overlapping chunk sentences."""
        query_terms = self._extract_terms(question)
        ranked_sentences: list[tuple[int, str, str]] = []

        for chunk in chunks:
            sentences = [sentence.strip() for sentence in SENTENCE_PATTERN.split(chunk.text) if sentence.strip()]
            for sentence in sentences:
                score = self._score_sentence(sentence, query_terms)
                if score > 0:
                    ranked_sentences.append((score, chunk.chunk_id, sentence))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)

        if not ranked_sentences:
            return RagLlmResponse(
                answer="I do not have enough grounded context in the retrieved chunks to answer this confidently.",
                uncertainty_flag=True,
                used_chunk_ids=[],
            )

        selected_sentences: list[str] = []
        used_chunk_ids: list[str] = []
        seen_sentences: set[str] = set()

        for _, chunk_id, sentence in ranked_sentences:
            if sentence in seen_sentences:
                continue
            selected_sentences.append(sentence)
            seen_sentences.add(sentence)
            if chunk_id not in used_chunk_ids:
                used_chunk_ids.append(chunk_id)
            if len(selected_sentences) >= 3:
                break

        answer = "Based on the retrieved context: " + " ".join(selected_sentences)
        uncertainty_flag = len(selected_sentences) < 2
        return RagLlmResponse(
            answer=answer,
            uncertainty_flag=uncertainty_flag,
            used_chunk_ids=used_chunk_ids,
        )

    @staticmethod
    def _extract_terms(text: str) -> set[str]:
        return set(WORD_PATTERN.findall(text.lower()))

    def _score_sentence(self, sentence: str, query_terms: set[str]) -> int:
        sentence_terms = self._extract_terms(sentence)
        return len(sentence_terms.intersection(query_terms))

"""Provider-isolated LLM client for extraction."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import httpx
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.core.langchain_utils import langchain_messages_to_openai
from app.extraction.prompts import (
    build_extraction_output_parser,
    build_extraction_prompt_input,
    build_extraction_prompt_template,
)
from app.extraction.schemas import LlmExtractionResponse
from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)


class ExtractionLlmClient:
    """OpenAI-compatible multimodal client for structured extraction."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.prompt_template = build_extraction_prompt_template()
        self.output_parser = build_extraction_output_parser()
        self.chain = (
            RunnableLambda(self._build_request_context)
            | RunnableLambda(self._post_chat_completion)
            | RunnableLambda(self._parse_response)
        )

    @property
    def is_configured(self) -> bool:
        return all(
            [
                self.settings.openai_base_url,
                self.settings.openai_api_key,
                self.settings.openai_model,
            ]
        )

    def extract_records(self, chunk: ChunkRecord) -> LlmExtractionResponse:
        """Call the configured multimodal model and parse structured JSON."""
        if not self.is_configured:
            raise RuntimeError("LLM extraction client is not configured")

        return self.chain.invoke(chunk)

    def _build_request_context(self, chunk: ChunkRecord) -> dict[str, Any]:
        prompt_value = self.prompt_template.invoke(
            build_extraction_prompt_input(
                chunk,
                max_records=self.settings.extraction_max_records_per_chunk,
                format_instructions=self.output_parser.get_format_instructions(),
            )
        )
        messages = langchain_messages_to_openai(prompt_value.to_messages())
        if messages:
            messages[-1]["content"] = self._build_user_content(messages[-1]["content"], chunk)
        return {"chunk": chunk, "messages": messages}

    def _post_chat_completion(self, context: dict[str, Any]) -> dict[str, Any]:
        chunk = context["chunk"]
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openai_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": context["messages"],
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            logger.info(
                "Generated extraction response with LangChain-orchestrated prompt",
                extra={"chunk_id": chunk.chunk_id, "file_name": chunk.file_name, "page_number": chunk.page_number},
            )
            return {"chunk": chunk, "response": response.json()}

    def _parse_response(self, context: dict[str, Any]) -> LlmExtractionResponse:
        content = context["response"]["choices"][0]["message"]["content"]
        return self.output_parser.parse(content)

    def _build_user_content(self, prompt_text: object, chunk: ChunkRecord) -> list[dict[str, object]] | str:
        text_content = str(prompt_text)
        if not chunk.image_path:
            return text_content

        image_path = Path(chunk.image_path)
        if not image_path.exists():
            return text_content

        encoded_image = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        return [
            {"type": "text", "text": text_content},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded_image}"},
            },
        ]

"""Provider-isolated SQL generation client."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.core.langchain_utils import langchain_messages_to_openai
from app.nl_sql.schemas import SqlQueryPlan
from app.nl_sql.sql_prompt import build_sql_output_parser, build_sql_prompt_input, build_sql_prompt_template

logger = logging.getLogger(__name__)


class OpenAICompatibleSqlClient:
    """OpenAI-compatible client for SQL generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.prompt_template = build_sql_prompt_template()
        self.output_parser = build_sql_output_parser()
        self.chain = (
            RunnableLambda(self._build_request_context)
            | RunnableLambda(self._post_chat_completion)
            | RunnableLambda(self._parse_response)
        )

    @property
    def is_configured(self) -> bool:
        return (
            self.settings.nl_sql_provider.strip().lower() == "openai_compatible"
            and bool(self._base_url)
            and bool(self._api_key)
            and bool(self._model)
        )

    def generate_sql(self, question: str) -> SqlQueryPlan:
        """Generate SQL for a natural-language question."""
        if not self.is_configured:
            raise RuntimeError("NL-to-SQL client is not configured")
        return self.chain.invoke(question)

    def _build_request_context(self, question: str) -> dict[str, Any]:
        prompt_value = self.prompt_template.invoke(
            build_sql_prompt_input(
                question=question,
                max_rows=self.settings.nl_sql_max_rows,
                format_instructions=self.output_parser.get_format_instructions(),
            )
        )
        return {"question": question, "messages": langchain_messages_to_openai(prompt_value.to_messages())}

    def _post_chat_completion(self, context: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "model": self._model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": context["messages"],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                f"{self._base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        logger.info(
            "Generated SQL with LangChain-orchestrated prompt",
            extra={"question": context["question"]},
        )
        return {"response": data}

    def _parse_response(self, context: dict[str, Any]) -> SqlQueryPlan:
        content = context["response"]["choices"][0]["message"]["content"]
        return self.output_parser.parse(content)

    @property
    def _base_url(self) -> str | None:
        return self.settings.nl_sql_base_url or self.settings.openai_base_url

    @property
    def _api_key(self) -> str | None:
        return self.settings.nl_sql_api_key or self.settings.openai_api_key

    @property
    def _model(self) -> str | None:
        return self.settings.nl_sql_model or self.settings.openai_model

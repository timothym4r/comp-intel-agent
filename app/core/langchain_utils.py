"""Small LangChain helpers shared across LLM-facing services."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def langchain_messages_to_openai(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain chat messages into OpenAI-compatible payloads."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            role = "system"
        elif isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:  # pragma: no cover - defensive branch for unexpected message types
            raise ValueError(f"Unsupported LangChain message type: {type(message).__name__}")

        converted.append({"role": role, "content": message.content})
    return converted

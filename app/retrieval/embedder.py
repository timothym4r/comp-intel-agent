"""Embedding provider implementations for retrieval."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Protocol

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"\b[a-z0-9]{2,}\b", flags=re.IGNORECASE)


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple strings."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one query string."""


class LocalHashEmbedder:
    """Deterministic local embedding provider for offline development."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts deterministically."""
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query string."""
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = TOKEN_PATTERN.findall(text.lower())
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], byteorder="big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude == 0:
            return vector
        return [value / magnitude for value in vector]


class OpenAICompatibleEmbedder:
    """OpenAI-compatible embeddings client."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts with a remote provider."""
        if not texts:
            return []
        return self._request_embeddings(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._request_embeddings([text])[0]

    def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        base_url = self._base_url
        api_key = self._api_key
        model = self._model
        if not base_url or not api_key or not model:
            raise RuntimeError("Embedding provider is not fully configured")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "input": inputs,
        }

        with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
            response = client.post(
                f"{base_url.rstrip('/')}/embeddings",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        embeddings = [item["embedding"] for item in data["data"]]
        logger.info(
            "Generated remote embeddings",
            extra={
                "provider": "openai_compatible",
                "input_count": len(inputs),
            },
        )
        return embeddings

    @property
    def _base_url(self) -> str | None:
        return self.settings.embedding_base_url or self.settings.openai_base_url

    @property
    def _api_key(self) -> str | None:
        return self.settings.embedding_api_key or self.settings.openai_api_key

    @property
    def _model(self) -> str | None:
        return self.settings.embedding_model


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """Build the configured embedding provider."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "openai_compatible":
        if not (settings.embedding_api_key or settings.openai_api_key):
            logger.warning(
                "Embedding provider is set to openai_compatible but no API key is configured; falling back to local_hash"
            )
            return LocalHashEmbedder(settings.embedding_dimension)
        return OpenAICompatibleEmbedder(settings)
    return LocalHashEmbedder(settings.embedding_dimension)

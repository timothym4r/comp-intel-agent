"""Tests for retrieval behavior with stubbed dependencies."""

from __future__ import annotations

import app.retrieval.retriever as retriever_module


def test_chunk_retriever_returns_results_from_store(monkeypatch, temp_settings) -> None:
    """Retriever should pass query text and top-k to the underlying store."""
    captured: dict[str, object] = {}

    class StubStore:
        def __init__(self, **kwargs) -> None:
            captured["init"] = kwargs

        def query(self, query_text: str, top_k: int):
            captured["query_text"] = query_text
            captured["top_k"] = top_k
            return ["stub-result"]

    monkeypatch.setattr(retriever_module, "ChromaChunkStore", StubStore)

    retriever = retriever_module.ChunkRetriever(settings=temp_settings)
    results = retriever.retrieve("pricing plans", top_k=3)

    assert results == ["stub-result"]
    assert captured["query_text"] == "pricing plans"
    assert captured["top_k"] == 3
    assert captured["init"]["collection_name"] == "test_chunks"


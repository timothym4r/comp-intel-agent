"""ChromaDB-backed chunk store."""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.ingestion.models import ChunkRecord
from app.retrieval.embedder import EmbeddingProvider
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class ChromaChunkStore:
    """Persist and query chunk embeddings in ChromaDB."""

    def __init__(
        self,
        *,
        persist_directory: str,
        collection_name: str,
        embedder: EmbeddingProvider,
    ) -> None:
        self.embedder = embedder
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> int:
        """Upsert chunk records into the vector store."""
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=self.embedder.embed_texts([chunk.text for chunk in chunks]),
            metadatas=[self._metadata_from_chunk(chunk) for chunk in chunks],
        )
        logger.info(
            "Upserted chunks into ChromaDB",
            extra={
                "chunk_count": len(chunks),
            },
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int) -> list[RetrievedChunk]:
        """Retrieve top-k chunk matches for a query."""
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query_text)],
            n_results=top_k,
        )

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[RetrievedChunk] = []
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances, strict=False):
            metadata = metadata or {}
            matches.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    file_name=str(metadata.get("file_name", "")),
                    page_number=int(metadata.get("page_number", 0)),
                    source_path=str(metadata.get("source_path", "")),
                    image_path=str(metadata["image_path"]) if metadata.get("image_path") is not None else None,
                    text=document,
                    distance=float(distance),
                )
            )

        logger.info(
            "Retrieved chunk matches from ChromaDB",
            extra={
                "query_text": query_text,
                "top_k": top_k,
                "match_count": len(matches),
            },
        )
        return matches

    @staticmethod
    def _metadata_from_chunk(chunk: ChunkRecord) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "file_name": chunk.file_name,
            "page_number": chunk.page_number,
            "source_path": chunk.source_path,
            "image_path": chunk.image_path,
        }

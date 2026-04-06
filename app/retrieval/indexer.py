"""Chunk indexing into ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path

from app.core.config import Settings, get_settings
from app.ingestion.models import ChunkRecord
from app.retrieval.embedder import build_embedder
from app.retrieval.store import ChromaChunkStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexingResult:
    """Summary of a chunk indexing run."""

    input_chunk_count: int
    indexed_chunk_count: int
    failed_chunk_count: int
    collection_name: str


class ChunkIndexer:
    """Read normalized chunks and index them into ChromaDB."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = ChromaChunkStore(
            persist_directory=self.settings.chroma_persist_directory,
            collection_name=self.settings.retrieval_collection_name,
            embedder=build_embedder(self.settings),
        )

    def index_chunks(self, input_path: str | Path | None = None) -> IndexingResult:
        """Index chunk JSONL into ChromaDB using idempotent upserts."""
        resolved_input_path = Path(input_path or self.settings.chunks_output_path)
        chunks, failed_chunk_count = self._read_chunks_jsonl(resolved_input_path)
        indexed_chunk_count = self.store.upsert_chunks(chunks)

        logger.info(
            "Completed chunk indexing run",
            extra={
                "input_path": str(resolved_input_path),
                "input_chunk_count": len(chunks),
                "indexed_chunk_count": indexed_chunk_count,
                "failed_chunk_count": failed_chunk_count,
                "collection_name": self.settings.retrieval_collection_name,
            },
        )
        return IndexingResult(
            input_chunk_count=len(chunks),
            indexed_chunk_count=indexed_chunk_count,
            failed_chunk_count=failed_chunk_count,
            collection_name=self.settings.retrieval_collection_name,
        )

    def _read_chunks_jsonl(self, input_path: Path) -> tuple[list[ChunkRecord], int]:
        if not input_path.exists():
            raise FileNotFoundError(f"Chunk JSONL file does not exist: {input_path}")

        valid_chunks: list[ChunkRecord] = []
        failed_rows = 0

        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    valid_chunks.append(ChunkRecord.model_validate(payload))
                except Exception as exc:
                    failed_rows += 1
                    logger.warning(
                        "Skipping invalid chunk row during indexing",
                        extra={
                            "input_path": str(input_path),
                            "line_number": line_number,
                            "error": str(exc),
                        },
                    )
        return valid_chunks, failed_rows

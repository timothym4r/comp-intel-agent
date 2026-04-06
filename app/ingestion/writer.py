"""Persistence for normalized chunk output."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)


class ChunkJsonlWriter:
    """Write chunk records to JSONL output."""

    def write(self, output_path: Path, chunks: list[ChunkRecord]) -> None:
        """Write all chunk records atomically to a JSONL file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with NamedTemporaryFile("w", encoding="utf-8", dir=output_path.parent, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            for chunk in chunks:
                temp_file.write(json.dumps(chunk.model_dump(), ensure_ascii=True) + "\n")

        temp_path.replace(output_path)
        logger.info(
            "Wrote chunk JSONL output",
            extra={
                "output_path": str(output_path),
                "chunk_count": len(chunks),
            },
        )


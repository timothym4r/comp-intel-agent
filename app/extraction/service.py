"""Structured extraction service and JSONL orchestration."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.config import Settings, get_settings
from app.db.repository import CompetitiveIntelRepository
from app.extraction.client import ExtractionLlmClient
from app.extraction.extractor import ExtractionAgent
from app.extraction.schemas import CompetitiveIntelRecord, ExtractionRunResult
from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)


class ExtractionService:
    """Run structured extraction against ingested chunk JSONL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.extractor = ExtractionAgent(
            llm_client=ExtractionLlmClient(self.settings),
            max_records=self.settings.extraction_max_records_per_chunk,
        )
        self.repository = CompetitiveIntelRepository(settings=self.settings)

    def extract_chunk(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        """Extract zero or more records from a single chunk."""
        return self.extractor.extract_chunk(chunk)

    def extract_jsonl(
        self,
        *,
        input_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> ExtractionRunResult:
        """Read ingested chunks from JSONL and write validated extraction records."""
        resolved_input_path = Path(input_path or self.settings.chunks_output_path)
        resolved_output_path = Path(output_path or self.settings.extractions_output_path)

        logger.info(
            "Starting extraction run",
            extra={
                "input_path": str(resolved_input_path),
                "output_path": str(resolved_output_path),
                "llm_configured": self.extractor.llm_client.is_configured,
            },
        )

        chunks = list(self._iter_chunks(resolved_input_path))
        all_records: list[CompetitiveIntelRecord] = []
        failed_chunk_count = 0

        for chunk in chunks:
            try:
                all_records.extend(self.extract_chunk(chunk))
            except Exception as exc:  # pragma: no cover - defensive
                failed_chunk_count += 1
                logger.exception(
                    "Unhandled chunk extraction failure",
                    extra={
                        "chunk_id": chunk.chunk_id,
                        "file_name": chunk.file_name,
                        "page_number": chunk.page_number,
                        "error": str(exc),
                    },
                )

        self._write_records(resolved_output_path, all_records)
        if self.settings.auto_load_sqlite_after_extract:
            self.repository.initialize()
            chunk_rows_loaded = self.repository.load_chunks_jsonl(resolved_input_path)
            insight_rows_loaded = self.repository.load_extractions_jsonl(resolved_output_path)
            logger.info(
                "Loaded extraction outputs into SQLite automatically",
                extra={
                    "sqlite_url": self.settings.sqlite_url,
                    "chunk_rows_loaded": chunk_rows_loaded,
                    "insight_rows_loaded": insight_rows_loaded,
                },
            )
        logger.info(
            "Completed extraction run",
            extra={
                "input_chunk_count": len(chunks),
                "output_record_count": len(all_records),
                "failed_chunk_count": failed_chunk_count,
                "output_path": str(resolved_output_path),
            },
        )
        return ExtractionRunResult(
            input_chunk_count=len(chunks),
            output_record_count=len(all_records),
            failed_chunk_count=failed_chunk_count,
            output_path=str(resolved_output_path),
        )

    def _iter_chunks(self, input_path: Path) -> list[ChunkRecord]:
        if not input_path.exists():
            raise FileNotFoundError(f"Chunk JSONL file does not exist: {input_path}")

        chunks: list[ChunkRecord] = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    chunks.append(ChunkRecord.model_validate(payload))
                except Exception as exc:
                    logger.warning(
                        "Skipping invalid chunk JSONL line",
                        extra={
                            "input_path": str(input_path),
                            "line_number": line_number,
                            "error": str(exc),
                        },
                    )
        return chunks

    def _write_records(self, output_path: Path, records: list[CompetitiveIntelRecord]) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=output_path.parent, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            for record in records:
                temp_file.write(json.dumps(record.to_public_dict(), ensure_ascii=True) + "\n")
        temp_path.replace(output_path)

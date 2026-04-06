"""Repositories and JSONL loaders for SQLite persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.db.init_db import initialize_database
from app.db.schema import CompetitorInsight, DocumentChunk
from app.db.session import get_session_factory
from app.extraction.schemas import CompetitiveIntelRecord
from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)


class CompetitiveIntelRepository:
    """Persist and read chunk/extraction data for downstream use."""

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.session_factory = session_factory or get_session_factory(self.settings)

    def initialize(self) -> None:
        """Initialize database schema if needed."""
        initialize_database(self.settings)

    def load_chunks_jsonl(self, input_path: str | Path | None = None) -> int:
        """Load ingested chunk JSONL into SQLite with idempotent upserts."""
        resolved_path = Path(input_path or self.settings.chunks_output_path)
        rows = self._read_jsonl_models(resolved_path, ChunkRecord)

        inserted_count = 0
        with self.session_factory() as session:
            for row in rows:
                stmt = sqlite_insert(DocumentChunk).values(
                    chunk_id=row.chunk_id,
                    file_name=row.file_name,
                    page_number=row.page_number,
                    source_path=row.source_path,
                    image_path=row.image_path,
                    text=row.text,
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=[DocumentChunk.chunk_id],
                    set_={
                        "file_name": row.file_name,
                        "page_number": row.page_number,
                        "source_path": row.source_path,
                        "image_path": row.image_path,
                        "text": row.text,
                    },
                )
                session.execute(stmt)
                inserted_count += 1
            session.commit()

        logger.info(
            "Loaded chunk rows into SQLite",
            extra={
                "input_path": str(resolved_path),
                "row_count": inserted_count,
            },
        )
        return inserted_count

    def load_extractions_jsonl(self, input_path: str | Path | None = None) -> int:
        """Load validated extraction JSONL into SQLite idempotently."""
        resolved_path = Path(input_path or self.settings.extractions_output_path)
        rows = self._read_jsonl_models(resolved_path, CompetitiveIntelRecord)

        inserted_count = 0
        with self.session_factory() as session:
            for row in rows:
                if not self._chunk_exists(session, row.chunk_id):
                    logger.warning(
                        "Skipping insight with missing chunk foreign key",
                        extra={
                            "chunk_id": row.chunk_id,
                            "file_name": row.file_name,
                            "page_number": row.page_number,
                        },
                    )
                    continue

                if self._insight_exists(session, row):
                    continue

                session.add(
                    CompetitorInsight(
                        chunk_id=row.chunk_id,
                        file_name=row.file_name,
                        page_number=row.page_number,
                        competitor_name=row.competitor_name,
                        feature_name=row.feature_name,
                        price_value=row.price_value,
                        price_currency=row.price_currency,
                        pros=row.pros,
                        cons=row.cons,
                        evidence_text=row.evidence_text,
                        confidence=row.confidence,
                        ambiguity_flag=row.ambiguity_flag,
                    )
                )
                inserted_count += 1

            session.commit()

        logger.info(
            "Loaded insight rows into SQLite",
            extra={
                "input_path": str(resolved_path),
                "row_count": inserted_count,
            },
        )
        return inserted_count

    def list_document_chunks(self, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch persisted chunk rows for downstream querying."""
        with self.session_factory() as session:
            stmt: Select[tuple[DocumentChunk]] = (
                select(DocumentChunk)
                .order_by(DocumentChunk.id.asc())
                .limit(limit)
            )
            return [self._chunk_to_dict(row) for row in session.execute(stmt).scalars().all()]

    def list_competitor_insights(self, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch persisted insight rows for downstream querying."""
        with self.session_factory() as session:
            stmt: Select[tuple[CompetitorInsight]] = (
                select(CompetitorInsight)
                .order_by(CompetitorInsight.id.asc())
                .limit(limit)
            )
            return [self._insight_to_dict(row) for row in session.execute(stmt).scalars().all()]

    def find_insights(
        self,
        *,
        competitor_name: str | None = None,
        feature_name: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch insight rows filtered by key structured fields."""
        with self.session_factory() as session:
            stmt: Select[tuple[CompetitorInsight]] = select(CompetitorInsight)
            if competitor_name:
                stmt = stmt.where(CompetitorInsight.competitor_name == competitor_name)
            if feature_name:
                stmt = stmt.where(CompetitorInsight.feature_name == feature_name)
            stmt = stmt.order_by(CompetitorInsight.id.asc()).limit(limit)
            return [self._insight_to_dict(row) for row in session.execute(stmt).scalars().all()]

    def _read_jsonl_models(self, input_path: Path, model_cls):  # type: ignore[no-untyped-def]
        if not input_path.exists():
            raise FileNotFoundError(f"JSONL file does not exist: {input_path}")

        rows = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    rows.append(model_cls.model_validate(payload))
                except Exception as exc:
                    logger.warning(
                        "Skipping invalid JSONL row during DB load",
                        extra={
                            "input_path": str(input_path),
                            "line_number": line_number,
                            "error": str(exc),
                        },
                    )
        return rows

    @staticmethod
    def _chunk_exists(session: Session, chunk_id: str) -> bool:
        stmt = select(DocumentChunk.id).where(DocumentChunk.chunk_id == chunk_id).limit(1)
        return session.execute(stmt).scalar_one_or_none() is not None

    @staticmethod
    def _insight_exists(session: Session, row: CompetitiveIntelRecord) -> bool:
        stmt = (
            select(CompetitorInsight.id)
            .where(CompetitorInsight.chunk_id == row.chunk_id)
            .where(CompetitorInsight.evidence_text == row.evidence_text)
            .where(CompetitorInsight.competitor_name.is_(row.competitor_name) if row.competitor_name is None else CompetitorInsight.competitor_name == row.competitor_name)
            .where(CompetitorInsight.feature_name.is_(row.feature_name) if row.feature_name is None else CompetitorInsight.feature_name == row.feature_name)
            .where(CompetitorInsight.price_value.is_(row.price_value) if row.price_value is None else CompetitorInsight.price_value == row.price_value)
            .where(CompetitorInsight.price_currency.is_(row.price_currency) if row.price_currency is None else CompetitorInsight.price_currency == row.price_currency)
            .limit(1)
        )
        return session.execute(stmt).scalar_one_or_none() is not None

    @staticmethod
    def _chunk_to_dict(row: DocumentChunk) -> dict[str, Any]:
        return {
            "id": row.id,
            "chunk_id": row.chunk_id,
            "file_name": row.file_name,
            "page_number": row.page_number,
            "source_path": row.source_path,
            "image_path": row.image_path,
            "text": row.text,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }

    @staticmethod
    def _insight_to_dict(row: CompetitorInsight) -> dict[str, Any]:
        price = None
        if row.price_value is not None:
            normalized_value = f"{row.price_value:g}"
            price = f"{row.price_currency} {normalized_value}".strip() if row.price_currency else normalized_value
        return {
            "id": row.id,
            "chunk_id": row.chunk_id,
            "file_name": row.file_name,
            "page_number": row.page_number,
            "competitor_name": row.competitor_name,
            "feature_name": row.feature_name,
            "price": price,
            "advantages": row.pros,
            "disadvantages": row.cons,
            "evidence_text": row.evidence_text,
            "confidence": row.confidence,
            "ambiguity_flag": row.ambiguity_flag,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }

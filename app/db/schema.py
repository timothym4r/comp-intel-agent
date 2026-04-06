"""SQLite schema and SQLAlchemy models."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative model."""


class DocumentChunk(Base):
    """Persisted ingested chunk with full provenance."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.current_timestamp(),
    )

    insights: Mapped[list["CompetitorInsight"]] = relationship(
        back_populates="chunk",
        primaryjoin="DocumentChunk.chunk_id == foreign(CompetitorInsight.chunk_id)",
    )


class CompetitorInsight(Base):
    """Persisted validated competitive intelligence record."""

    __tablename__ = "competitor_insights"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("document_chunks.chunk_id"),
        nullable=False,
        index=True,
    )
    file_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    competitor_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    feature_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    price_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    price_currency: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    pros: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    cons: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    ambiguity_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.current_timestamp(),
    )

    chunk: Mapped[DocumentChunk | None] = relationship(
        back_populates="insights",
        primaryjoin="foreign(CompetitorInsight.chunk_id) == DocumentChunk.chunk_id",
    )


Index("ix_competitor_insights_chunk_file_page", CompetitorInsight.chunk_id, CompetitorInsight.file_name, CompetitorInsight.page_number)

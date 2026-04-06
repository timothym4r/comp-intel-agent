"""Data models for PDF ingestion."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class PdfPage(BaseModel):
    """A single page extracted from a PDF file."""

    file_name: str
    source_path: str
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    image_path: str | None = None


class ChunkRecord(BaseModel):
    """A normalized page-aware chunk ready for downstream processing."""

    chunk_id: str
    file_name: str
    page_number: int = Field(ge=1)
    source_path: str
    image_path: str | None = None
    text: str = Field(min_length=1)

    @classmethod
    def build(
        cls,
        *,
        file_path: Path,
        page_number: int,
        chunk_index: int,
        text: str,
        image_path: str | None = None,
    ) -> "ChunkRecord":
        """Create a chunk record with a deterministic chunk ID."""
        stem = file_path.stem.lower().replace(" ", "_")
        return cls(
            chunk_id=f"{stem}_p{page_number}_c{chunk_index}",
            file_name=file_path.name,
            page_number=page_number,
            source_path=str(file_path),
            image_path=image_path,
            text=text,
        )

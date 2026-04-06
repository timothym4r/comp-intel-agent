"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    """Return isolated settings backed by temporary local storage."""
    data_dir = tmp_path / "data"
    settings = Settings(
        sqlite_url=f"sqlite:///{tmp_path / 'competitive_intel.db'}",
        chroma_persist_directory=str(data_dir / "chroma"),
        raw_data_directory=str(data_dir / "raw"),
        processed_data_directory=str(data_dir / "processed"),
        chunks_output_path=str(data_dir / "processed" / "chunks.jsonl"),
        processed_pages_directory=str(data_dir / "processed" / "pages"),
        extractions_output_path=str(data_dir / "processed" / "extractions.jsonl"),
        retrieval_collection_name="test_chunks",
    )
    settings.ensure_directories()
    return settings

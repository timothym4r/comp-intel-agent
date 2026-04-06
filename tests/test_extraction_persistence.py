"""Tests for extraction persistence behavior."""

from __future__ import annotations

import json
from pathlib import Path

from app.db.repository import CompetitiveIntelRepository
from app.extraction.schemas import CompetitiveIntelRecord
from app.extraction.service import ExtractionService


def test_extract_jsonl_auto_loads_sqlite(temp_settings, monkeypatch) -> None:
    """Extraction should refresh SQLite automatically when enabled."""
    chunks_path = Path(temp_settings.chunks_output_path)
    chunks_path.write_text(
        json.dumps(
            {
                "chunk_id": "acme_p1_c0",
                "file_name": "acme.md",
                "page_number": 1,
                "source_path": "data/raw/acme.md",
                "image_path": None,
                "text": "Acme Pro starts at USD 49 and includes automation.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    service = ExtractionService(settings=temp_settings)

    def stub_extract_chunk(_chunk):
        return [
            CompetitiveIntelRecord(
                competitor_name="Acme",
                feature_name="automation",
                price="USD 49",
                advantages=["automation"],
                disadvantages=None,
                evidence_text="Acme Pro starts at USD 49 and includes automation.",
                file_name="acme.md",
                page_number=1,
                chunk_id="acme_p1_c0",
                image_path=None,
                confidence=0.9,
                ambiguity_flag=False,
            )
        ]

    monkeypatch.setattr(service, "extract_chunk", stub_extract_chunk)

    result = service.extract_jsonl()

    repository = CompetitiveIntelRepository(settings=temp_settings)
    assert result.output_record_count == 1
    extraction_row = json.loads(Path(temp_settings.extractions_output_path).read_text(encoding="utf-8").strip())
    assert extraction_row["price"] == "USD 49"
    assert extraction_row["advantages"] == ["automation"]
    assert "price_value" not in extraction_row
    assert "price_currency" not in extraction_row
    assert "pros" not in extraction_row
    assert "cons" not in extraction_row
    assert len(repository.list_document_chunks()) == 1
    insights = repository.list_competitor_insights()
    assert len(insights) == 1
    assert insights[0]["price"] == "USD 49"
    assert insights[0]["advantages"] == ["automation"]
    assert "pros" not in insights[0]

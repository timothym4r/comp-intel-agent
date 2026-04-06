"""Tests for ingestion helpers."""

from __future__ import annotations

from app.ingestion.pdf_loader import PdfLoader


def test_normalize_page_text_compacts_whitespace_and_keeps_paragraphs() -> None:
    """Page normalization should preserve blank-line paragraph boundaries."""
    raw_text = "  Pricing Overview \r\n\r\n Pro   plan  \n starts at   USD 49 \n\n  Enterprise tier "

    normalized = PdfLoader._normalize_page_text(raw_text)

    assert normalized == "Pricing Overview\n\nPro plan\nstarts at USD 49\n\nEnterprise tier"

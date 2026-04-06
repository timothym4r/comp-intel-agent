"""Tests for Markdown ingestion helpers."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.markdown_loader import MarkdownLoader


def test_markdown_loader_splits_heading_sections(tmp_path: Path) -> None:
    """Markdown files should be split into heading-aware pseudo-pages."""
    file_path = tmp_path / "competitor.md"
    file_path.write_text("# Pricing\nPlan starts at USD 49\n\n## Features\nAutomation and analytics\n", encoding="utf-8")

    pages = MarkdownLoader().load_pages(file_path)

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "Pricing" in pages[0].text
    assert pages[1].page_number == 2
    assert "Features" in pages[1].text

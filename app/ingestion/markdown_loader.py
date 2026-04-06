"""Markdown loading utilities."""

from __future__ import annotations

import logging
from pathlib import Path

from app.ingestion.models import PdfPage

logger = logging.getLogger(__name__)


class MarkdownLoadError(Exception):
    """Raised when a Markdown file cannot be loaded safely."""


class MarkdownLoader:
    """Load Markdown files into pseudo-pages for downstream chunking."""

    def load_pages(self, file_path: Path) -> list[PdfPage]:
        """Extract normalized text sections from a Markdown file."""
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise MarkdownLoadError(f"Could not read Markdown file: {file_path}") from exc

        normalized = self._normalize_markdown(raw_text)
        if not normalized:
            raise MarkdownLoadError(f"No extractable text found in Markdown file: {file_path}")

        sections = self._split_sections(normalized)
        pages = [
            PdfPage(
                file_name=file_path.name,
                source_path=str(file_path),
                page_number=index,
                text=section,
                image_path=None,
            )
            for index, section in enumerate(sections, start=1)
            if section.strip()
        ]
        if not pages:
            raise MarkdownLoadError(f"No usable sections found in Markdown file: {file_path}")

        logger.info(
            "Loaded Markdown sections",
            extra={
                "file_name": file_path.name,
                "source_path": str(file_path),
                "section_count": len(pages),
            },
        )
        return pages

    @staticmethod
    def _normalize_markdown(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip() for line in text.split("\n")]

        normalized_lines: list[str] = []
        blank_pending = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if normalized_lines:
                    blank_pending = True
                continue

            compact_line = " ".join(stripped.split())
            if blank_pending and normalized_lines:
                normalized_lines.append("")
            normalized_lines.append(compact_line)
            blank_pending = False

        return "\n".join(normalized_lines).strip()

    @staticmethod
    def _split_sections(text: str) -> list[str]:
        sections: list[str] = []
        current: list[str] = []

        for line in text.split("\n"):
            if line.startswith("#") and current:
                sections.append("\n".join(current).strip())
                current = [line]
                continue
            current.append(line)

        if current:
            sections.append("\n".join(current).strip())
        return sections or [text]

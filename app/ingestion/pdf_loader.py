"""PDF loading utilities."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from app.ingestion.models import PdfPage

logger = logging.getLogger(__name__)


class PdfLoadError(Exception):
    """Raised when a PDF cannot be loaded safely."""


class PdfLoader:
    """Load PDF files into page-aware text records."""

    def load_pages(self, file_path: Path, image_paths: dict[int, str | None] | None = None) -> list[PdfPage]:
        """Extract text from a PDF file page by page."""
        try:
            pdf_bytes = file_path.read_bytes()
        except OSError as exc:
            raise PdfLoadError(f"Could not read PDF file: {file_path}") from exc

        try:
            reader = PdfReader(BytesIO(pdf_bytes))
        except Exception as exc:
            raise PdfLoadError(f"Invalid or corrupted PDF: {file_path}") from exc

        pages: list[PdfPage] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception as exc:
                logger.warning(
                    "Failed to extract one page from PDF",
                    extra={
                        "file_name": file_path.name,
                        "source_path": str(file_path),
                        "page_number": page_number,
                        "error": str(exc),
                    },
                )
                continue

            normalized = self._normalize_page_text(raw_text)
            if not normalized:
                logger.info(
                    "Skipping empty PDF page",
                    extra={
                        "file_name": file_path.name,
                        "source_path": str(file_path),
                        "page_number": page_number,
                    },
                )
                continue

            pages.append(
                PdfPage(
                    file_name=file_path.name,
                    source_path=str(file_path),
                    page_number=page_number,
                    text=normalized,
                    image_path=(image_paths or {}).get(page_number),
                )
            )

        if not pages:
            raise PdfLoadError(f"No extractable text found in PDF: {file_path}")

        logger.info(
            "Loaded PDF pages",
            extra={
                "file_name": file_path.name,
                "source_path": str(file_path),
                "page_count": len(pages),
            },
        )
        return pages

    @staticmethod
    def _normalize_page_text(text: str) -> str:
        """Normalize page text while preserving paragraph boundaries where possible."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.strip() for line in text.split("\n")]

        normalized_lines: list[str] = []
        blank_pending = False
        for line in lines:
            if not line:
                if normalized_lines:
                    blank_pending = True
                continue

            compact_line = " ".join(line.split())
            if blank_pending and normalized_lines:
                normalized_lines.append("")
            normalized_lines.append(compact_line)
            blank_pending = False

        return "\n".join(normalized_lines).strip()

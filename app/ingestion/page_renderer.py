"""PDF page rendering utilities."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pypdfium2 as pdfium

logger = logging.getLogger(__name__)

SLUG_PATTERN = re.compile(r"[^a-zA-Z0-9_-]+")


class PdfRenderError(Exception):
    """Raised when a PDF cannot be opened for rendering."""


class PdfPageRenderer:
    """Render PDF pages as PNG images."""

    def __init__(self, *, output_directory: Path, dpi: int = 144) -> None:
        self.output_directory = output_directory
        self.dpi = dpi

    def render_pages(self, file_path: Path) -> dict[int, str | None]:
        """Render each PDF page and return page-number to image-path mappings."""
        try:
            document = pdfium.PdfDocument(str(file_path))
        except Exception as exc:
            raise PdfRenderError(f"Could not open PDF for rendering: {file_path}") from exc

        page_image_paths: dict[int, str | None] = {}
        file_output_directory = self.output_directory / self._slugify(file_path.stem)
        file_output_directory.mkdir(parents=True, exist_ok=True)
        scale = self.dpi / 72.0

        try:
            for page_index in range(len(document)):
                page_number = page_index + 1
                image_output_path = file_output_directory / f"page_{page_number:04d}.png"

                try:
                    page = document[page_index]
                    pil_image = page.render(scale=scale).to_pil()
                    pil_image.save(image_output_path, format="PNG")
                    page_image_paths[page_number] = str(image_output_path)
                except Exception as exc:
                    page_image_paths[page_number] = None
                    logger.warning(
                        "Failed to render PDF page image",
                        extra={
                            "file_name": file_path.name,
                            "source_path": str(file_path),
                            "page_number": page_number,
                            "image_output_path": str(image_output_path),
                            "error": str(exc),
                        },
                    )
        finally:
            document.close()

        logger.info(
            "Rendered PDF page images",
            extra={
                "file_name": file_path.name,
                "source_path": str(file_path),
                "rendered_page_count": sum(1 for path in page_image_paths.values() if path),
                "total_page_count": len(page_image_paths),
                "pages_directory": str(file_output_directory),
            },
        )
        return page_image_paths

    @staticmethod
    def _slugify(value: str) -> str:
        """Normalize a file stem for directory naming."""
        return SLUG_PATTERN.sub("_", value.strip().lower()).strip("_") or "document"

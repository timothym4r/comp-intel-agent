"""Document ingestion pipeline service."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

from app.core.config import Settings, get_settings
from app.ingestion.chunker import ChunkingConfig, PageAwareChunker
from app.ingestion.markdown_loader import MarkdownLoadError, MarkdownLoader
from app.ingestion.models import ChunkRecord
from app.ingestion.page_renderer import PdfPageRenderer, PdfRenderError
from app.ingestion.pdf_loader import PdfLoadError, PdfLoader
from app.ingestion.writer import ChunkJsonlWriter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Summary of one ingestion run."""

    processed_files: int
    failed_files: int
    chunk_count: int
    output_path: str


class IngestionService:
    """Run PDF ingestion from the raw data folder into normalized chunks."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        pdf_loader: PdfLoader | None = None,
        markdown_loader: MarkdownLoader | None = None,
        page_renderer: PdfPageRenderer | None = None,
        chunker: PageAwareChunker | None = None,
        writer: ChunkJsonlWriter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pdf_loader = pdf_loader or PdfLoader()
        self.markdown_loader = markdown_loader or MarkdownLoader()
        self.page_renderer = page_renderer or PdfPageRenderer(
            output_directory=Path(self.settings.processed_pages_directory),
            dpi=self.settings.ingestion_render_dpi,
        )
        self.chunker = chunker or PageAwareChunker(
            ChunkingConfig(
                chunk_size=self.settings.ingestion_chunk_size,
                chunk_overlap=self.settings.ingestion_chunk_overlap,
            )
        )
        self.writer = writer or ChunkJsonlWriter()

    def ingest(self) -> IngestionResult:
        """Process every supported document in the configured raw directory."""
        raw_directory = Path(self.settings.raw_data_directory)
        output_path = Path(self.settings.chunks_output_path)
        pdf_paths = sorted(raw_directory.glob("*.pdf"))
        markdown_paths = sorted(raw_directory.glob("*.md"))
        document_paths = [*pdf_paths, *markdown_paths]

        logger.info(
            "Starting document ingestion",
            extra={
                "raw_directory": str(raw_directory),
                "output_path": str(output_path),
                "pdf_file_count": len(pdf_paths),
                "markdown_file_count": len(markdown_paths),
                "document_file_count": len(document_paths),
            },
        )

        chunk_records: list[ChunkRecord] = []
        processed_files = 0
        failed_files = 0

        for document_path in document_paths:
            try:
                if document_path.suffix.lower() == ".pdf":
                    pages = self._load_pdf_pages(document_path)
                elif document_path.suffix.lower() == ".md":
                    pages = self.markdown_loader.load_pages(document_path)
                else:  # pragma: no cover - defensive
                    logger.warning(
                        "Skipping unsupported document type",
                        extra={"source_path": str(document_path)},
                    )
                    continue

                file_chunks = self.chunker.chunk_pages(document_path, pages)
                chunk_records.extend(file_chunks)
                processed_files += 1
                logger.info(
                    "Processed document successfully",
                    extra={
                        "file_name": document_path.name,
                        "source_path": str(document_path),
                        "page_count": len(pages),
                        "chunk_count": len(file_chunks),
                        "rendered_image_count": sum(1 for page in pages if page.image_path),
                    },
                )
            except (PdfLoadError, MarkdownLoadError) as exc:
                failed_files += 1
                logger.exception(
                    "Skipping invalid document",
                    extra={
                        "file_name": document_path.name,
                        "source_path": str(document_path),
                        "error": str(exc),
                    },
                )
            except Exception as exc:  # pragma: no cover - defensive
                failed_files += 1
                logger.exception(
                    "Unexpected ingestion failure",
                    extra={
                        "file_name": document_path.name,
                        "source_path": str(document_path),
                        "error": str(exc),
                    },
                )

        self.writer.write(output_path, chunk_records)
        logger.info(
            "Completed PDF ingestion",
            extra={
                "processed_files": processed_files,
                "failed_files": failed_files,
                "chunk_count": len(chunk_records),
                "output_path": str(output_path),
            },
        )
        return IngestionResult(
            processed_files=processed_files,
            failed_files=failed_files,
            chunk_count=len(chunk_records),
            output_path=str(output_path),
        )

    def _load_pdf_pages(self, file_path: Path):
        page_image_paths: dict[int, str | None] = {}
        try:
            page_image_paths = self.page_renderer.render_pages(file_path)
        except PdfRenderError as exc:
            logger.warning(
                "Continuing ingestion without page images",
                extra={
                    "file_name": file_path.name,
                    "source_path": str(file_path),
                    "error": str(exc),
                },
            )

        return self.pdf_loader.load_pages(file_path, image_paths=page_image_paths)

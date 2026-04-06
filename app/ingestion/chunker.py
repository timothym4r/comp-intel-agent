"""Page-aware text chunking."""

from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path

from app.ingestion.models import ChunkRecord, PdfPage

SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunking configuration."""

    chunk_size: int
    chunk_overlap: int


class PageAwareChunker:
    """Chunk PDF pages without crossing page boundaries."""

    def __init__(self, config: ChunkingConfig) -> None:
        if config.chunk_overlap >= config.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.config = config

    def chunk_pages(self, file_path: Path, pages: list[PdfPage]) -> list[ChunkRecord]:
        """Convert extracted pages into normalized chunks."""
        chunk_records: list[ChunkRecord] = []

        for page in pages:
            page_chunks = self._chunk_single_page(file_path=file_path, page=page)
            chunk_records.extend(page_chunks)

        return chunk_records

    def _chunk_single_page(self, *, file_path: Path, page: PdfPage) -> list[ChunkRecord]:
        blocks = self._prepare_blocks(page.text)
        chunks: list[str] = []
        current = ""

        for block in blocks:
            candidate = block if not current else f"{current}\n\n{block}"
            if len(candidate) <= self.config.chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current.strip())
                current = self._overlap_prefix(current=current, next_block=block)
                if len(current) > self.config.chunk_size:
                    chunks.extend(self._split_long_block(current))
                    current = ""
                continue

            chunks.extend(self._split_long_block(block))

        if current.strip():
            chunks.append(current.strip())

        return [
            ChunkRecord.build(
                file_path=file_path,
                page_number=page.page_number,
                chunk_index=index,
                text=chunk_text,
                image_path=page.image_path,
            )
            for index, chunk_text in enumerate(chunks)
            if chunk_text.strip()
        ]

    def _prepare_blocks(self, page_text: str) -> list[str]:
        raw_blocks = [block.strip() for block in page_text.split("\n\n") if block.strip()]
        if not raw_blocks:
            raw_blocks = [line.strip() for line in page_text.split("\n") if line.strip()]

        merged_blocks: list[str] = []
        index = 0
        while index < len(raw_blocks):
            block = raw_blocks[index]
            if self._looks_like_heading(block) and index + 1 < len(raw_blocks):
                merged_blocks.append(f"{block}\n{raw_blocks[index + 1]}")
                index += 2
                continue
            merged_blocks.append(block)
            index += 1

        return merged_blocks

    def _split_long_block(self, block: str) -> list[str]:
        sentences = [sentence.strip() for sentence in SENTENCE_BOUNDARY_PATTERN.split(block) if sentence.strip()]
        if len(sentences) <= 1:
            return self._split_by_char_boundary(block)

        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = sentence if not current else f"{current} {sentence}"
            if len(candidate) <= self.config.chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current.strip())
            current = sentence

        if current.strip():
            chunks.append(current.strip())

        flattened: list[str] = []
        for chunk in chunks:
            if len(chunk) > self.config.chunk_size:
                flattened.extend(self._split_by_char_boundary(chunk))
            else:
                flattened.append(chunk)
        return flattened

    def _split_by_char_boundary(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        normalized = " ".join(text.split())

        while start < len(normalized):
            stop = min(start + self.config.chunk_size, len(normalized))
            if stop < len(normalized):
                boundary = normalized.rfind(" ", start, stop)
                if boundary > start:
                    stop = boundary

            chunk = normalized[start:stop].strip()
            if chunk:
                chunks.append(chunk)

            if stop >= len(normalized):
                break
            start = max(0, stop - self.config.chunk_overlap)

        return chunks

    def _overlap_prefix(self, *, current: str, next_block: str) -> str:
        if self.config.chunk_overlap <= 0:
            return next_block

        overlap = current[-self.config.chunk_overlap :].strip()
        return f"{overlap}\n\n{next_block}".strip() if overlap else next_block

    @staticmethod
    def _looks_like_heading(block: str) -> bool:
        single_line = " ".join(block.split())
        if len(single_line) > 120:
            return False
        if single_line.endswith((".", "?", "!")):
            return False
        words = single_line.split()
        if not words or len(words) > 12:
            return False
        return single_line.isupper() or single_line.istitle()

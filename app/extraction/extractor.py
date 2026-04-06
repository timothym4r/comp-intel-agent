"""Single-chunk extraction logic."""

from __future__ import annotations

import json
import logging
import re

from pydantic import ValidationError

from app.extraction.client import ExtractionLlmClient
from app.extraction.normalizer import normalize_candidate
from app.extraction.schemas import CompetitiveIntelRecord, ExtractionCandidate, build_record_from_candidate
from app.ingestion.models import ChunkRecord

logger = logging.getLogger(__name__)

PRICE_CONTEXT_PATTERN = re.compile(
    r"(?P<evidence>(?:price|pricing|plan|plans|subscription|cost|starts at|starting at|per month|per seat|per user|free tier|paid tier)[^.]{0,120})",
    flags=re.IGNORECASE,
)
AMOUNT_PATTERN = re.compile(r"(?P<currency>USD|EUR|GBP|JPY|CAD|AUD|\$|€|£|¥)?\s?(?P<value>\d[\d,]*(?:\.\d+)?)")
FEATURE_PATTERN = re.compile(
    r"(?P<evidence>(?:includes|offers|supports|comes with)\s+[^.]{0,180}(?:api|integration|integrations|analytics|dashboard|workflow|automation|security|compliance|reporting|feature|features|alerts?)[^.]{0,180})",
    flags=re.IGNORECASE,
)


class ChunkExtractor:
    """Extract normalized records from a single chunk."""

    def __init__(self, llm_client: ExtractionLlmClient, max_records: int) -> None:
        self.llm_client = llm_client
        self.max_records = max_records

    def extract_chunk(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        """Extract zero or more validated records from one chunk."""
        try:
            if self.llm_client.is_configured:
                return self._extract_with_llm(chunk)
            return self._extract_with_heuristics(chunk)
        except Exception as exc:
            logger.exception(
                "Chunk extraction failed",
                extra={
                    "chunk_id": chunk.chunk_id,
                    "file_name": chunk.file_name,
                    "page_number": chunk.page_number,
                    "error": str(exc),
                },
            )
            return []

    def _extract_with_llm(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        response = self.llm_client.extract_records(chunk)
        validated: list[CompetitiveIntelRecord] = []

        for candidate in response.records[: self.max_records]:
            record = self._validate_candidate(chunk, candidate)
            if record is not None:
                validated.append(record)

        logger.info(
            "Extracted records with LLM",
            extra={
                "chunk_id": chunk.chunk_id,
                "file_name": chunk.file_name,
                "page_number": chunk.page_number,
                "record_count": len(validated),
            },
        )
        return validated

    def _extract_with_heuristics(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        candidates: list[ExtractionCandidate] = []

        price_candidate = self._build_price_candidate(chunk)
        if price_candidate is not None:
            candidates.append(price_candidate)

        feature_candidate = self._build_feature_candidate(chunk)
        if feature_candidate is not None:
            candidates.append(feature_candidate)

        validated: list[CompetitiveIntelRecord] = []
        for candidate in candidates[: self.max_records]:
            record = self._validate_candidate(chunk, candidate)
            if record is not None:
                validated.append(record)

        logger.info(
            "Extracted records with heuristic fallback",
            extra={
                "chunk_id": chunk.chunk_id,
                "file_name": chunk.file_name,
                "page_number": chunk.page_number,
                "record_count": len(validated),
            },
        )
        return validated

    def _validate_candidate(self, chunk: ChunkRecord, candidate: ExtractionCandidate) -> CompetitiveIntelRecord | None:
        try:
            normalized = normalize_candidate(candidate)
            if normalized.evidence_text not in chunk.text:
                logger.warning(
                    "Dropping candidate with non-grounded evidence",
                    extra={
                        "chunk_id": chunk.chunk_id,
                        "file_name": chunk.file_name,
                        "page_number": chunk.page_number,
                        "candidate": json.dumps(candidate.model_dump(), ensure_ascii=True),
                    },
                )
                return None

            record = build_record_from_candidate(chunk, normalized)

            if record.price_value is not None and record.price_currency is None:
                record = record.model_copy(update={"ambiguity_flag": True})

            return record
        except (ValidationError, ValueError) as exc:
            logger.warning(
                "Dropping invalid extraction candidate",
                extra={
                    "chunk_id": chunk.chunk_id,
                    "file_name": chunk.file_name,
                    "page_number": chunk.page_number,
                    "error": str(exc),
                    "candidate": json.dumps(candidate.model_dump(), ensure_ascii=True),
                },
            )
            return None

    def _build_price_candidate(self, chunk: ChunkRecord) -> ExtractionCandidate | None:
        price_context_match = PRICE_CONTEXT_PATTERN.search(chunk.text)
        if price_context_match is None:
            return None

        evidence_text = price_context_match.group("evidence").strip()
        amount_match = AMOUNT_PATTERN.search(evidence_text)
        if amount_match is None:
            return None

        return ExtractionCandidate(
            competitor_name=None,
            feature_name=None,
            price_value=amount_match.group("value"),
            price_currency=amount_match.group("currency"),
            pros=None,
            cons=None,
            evidence_text=evidence_text,
            confidence=0.45,
            ambiguity_flag=True,
        )

    def _build_feature_candidate(self, chunk: ChunkRecord) -> ExtractionCandidate | None:
        feature_match = FEATURE_PATTERN.search(chunk.text)
        if feature_match is None:
            return None

        evidence_text = feature_match.group("evidence").strip()
        feature_name = evidence_text.split(maxsplit=1)[-1] if " " in evidence_text else None
        return ExtractionCandidate(
            competitor_name=None,
            feature_name=feature_name,
            price_value=None,
            price_currency=None,
            pros=None,
            cons=None,
            evidence_text=evidence_text,
            confidence=0.35,
            ambiguity_flag=True,
        )

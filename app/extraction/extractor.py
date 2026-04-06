"""Single-chunk extraction logic."""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class ExtractionAgentState:
    """State passed through the agent-style extraction pipeline."""

    chunk: ChunkRecord
    strategy: str
    observations: dict[str, bool] = field(default_factory=dict)
    candidates: list[ExtractionCandidate] = field(default_factory=list)
    records: list[CompetitiveIntelRecord] = field(default_factory=list)


class ExtractionAgent:
    """Agent-style extraction pipeline that observes, extracts, and grounds records."""

    def __init__(self, llm_client: ExtractionLlmClient, max_records: int) -> None:
        self.llm_client = llm_client
        self.max_records = max_records

    def extract_chunk(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        """Extract zero or more validated records from one chunk."""
        return self.run(chunk)

    def run(self, chunk: ChunkRecord) -> list[CompetitiveIntelRecord]:
        """Run the full agent-style extraction flow for one chunk."""
        try:
            state = self._observe_chunk(chunk)
            state = self._propose_candidates(state)
            state = self._review_candidates(state)
            state = self._ground_records(state)
            return state.records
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

    def _observe_chunk(self, chunk: ChunkRecord) -> ExtractionAgentState:
        """Choose an extraction strategy for the current chunk."""
        strategy = "llm" if self.llm_client.is_configured else "heuristic"
        lowered_text = chunk.text.lower()
        observations = {
            "mentions_price": bool(PRICE_CONTEXT_PATTERN.search(chunk.text)),
            "mentions_feature_language": bool(FEATURE_PATTERN.search(chunk.text)),
            "looks_like_market_commentary": any(
                marker in lowered_text
                for marker in ("revenue", "installs", "market share", "retention", "growth", "genre")
            ),
        }
        logger.info(
            "Planned extraction strategy for chunk",
            extra={
                "chunk_id": chunk.chunk_id,
                "file_name": chunk.file_name,
                "page_number": chunk.page_number,
                "strategy": strategy,
                "observations": observations,
            },
        )
        return ExtractionAgentState(chunk=chunk, strategy=strategy, observations=observations)

    def _propose_candidates(self, state: ExtractionAgentState) -> ExtractionAgentState:
        """Extract candidate records from the chunk using the selected strategy."""
        if state.strategy == "llm":
            candidates = self._extract_candidates_with_llm(state.chunk)
        else:
            candidates = self._extract_candidates_with_heuristics(state.chunk)
        state.candidates = candidates[: self.max_records]
        return state

    def _review_candidates(self, state: ExtractionAgentState) -> ExtractionAgentState:
        """Review proposed candidates before grounding them into final records."""
        reviewed: list[ExtractionCandidate] = []
        for candidate in state.candidates:
            normalized = normalize_candidate(candidate)
            has_competitive_signal = any(
                [
                    normalized.competitor_name,
                    normalized.feature_name,
                    normalized.price,
                    normalized.price_value is not None,
                    normalized.advantages,
                    normalized.disadvantages,
                ]
            )
            if not has_competitive_signal and state.observations.get("looks_like_market_commentary"):
                logger.info(
                    "Rejected candidate during agent review due to low competitive-intelligence signal",
                    extra={
                        "chunk_id": state.chunk.chunk_id,
                        "file_name": state.chunk.file_name,
                        "page_number": state.chunk.page_number,
                        "candidate": json.dumps(candidate.model_dump(), ensure_ascii=True),
                    },
                )
                continue
            reviewed.append(normalized)

        state.candidates = reviewed
        logger.info(
            "Reviewed extraction candidates",
            extra={
                "chunk_id": state.chunk.chunk_id,
                "file_name": state.chunk.file_name,
                "page_number": state.chunk.page_number,
                "reviewed_candidate_count": len(reviewed),
            },
        )
        return state

    def _ground_records(self, state: ExtractionAgentState) -> ExtractionAgentState:
        """Validate, normalize, and ground extracted candidates."""
        validated: list[CompetitiveIntelRecord] = []
        for candidate in state.candidates:
            record = self._validate_candidate(state.chunk, candidate)
            if record is not None:
                validated.append(record)

        state.records = validated

        logger.info(
            "Completed agent-style chunk extraction",
            extra={
                "chunk_id": state.chunk.chunk_id,
                "file_name": state.chunk.file_name,
                "page_number": state.chunk.page_number,
                "strategy": state.strategy,
                "candidate_count": len(state.candidates),
                "record_count": len(validated),
            },
        )
        return state

    def _extract_candidates_with_llm(self, chunk: ChunkRecord) -> list[ExtractionCandidate]:
        """Use the LLM-backed path to extract candidate records."""
        response = self.llm_client.extract_records(chunk)
        logger.info(
            "Proposed extraction candidates with LLM",
            extra={
                "chunk_id": chunk.chunk_id,
                "file_name": chunk.file_name,
                "page_number": chunk.page_number,
                "candidate_count": len(response.records),
            },
        )
        return response.records

    def _extract_candidates_with_heuristics(self, chunk: ChunkRecord) -> list[ExtractionCandidate]:
        """Use the conservative heuristic fallback to extract candidate records."""
        candidates: list[ExtractionCandidate] = []
        price_candidate = self._build_price_candidate(chunk)
        if price_candidate is not None:
            candidates.append(price_candidate)

        feature_candidate = self._build_feature_candidate(chunk)
        if feature_candidate is not None:
            candidates.append(feature_candidate)

        logger.info(
            "Proposed extraction candidates with heuristic fallback",
            extra={
                "chunk_id": chunk.chunk_id,
                "file_name": chunk.file_name,
                "page_number": chunk.page_number,
                "candidate_count": len(candidates),
            },
        )
        return candidates

    def _validate_candidate(self, chunk: ChunkRecord, candidate: ExtractionCandidate) -> CompetitiveIntelRecord | None:
        try:
            if candidate.evidence_text not in chunk.text:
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

            if not any(
                [
                    candidate.competitor_name,
                    candidate.feature_name,
                    candidate.price,
                    candidate.price_value is not None,
                    candidate.price_currency,
                    candidate.advantages,
                    candidate.disadvantages,
                ]
            ):
                logger.info(
                    "Dropping extraction candidate with no usable competitive-intelligence fields",
                    extra={
                        "chunk_id": chunk.chunk_id,
                        "file_name": chunk.file_name,
                        "page_number": chunk.page_number,
                        "candidate": json.dumps(candidate.model_dump(), ensure_ascii=True),
                    },
                )
                return None

            record = build_record_from_candidate(chunk, candidate)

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
            price=None,
            price_value=amount_match.group("value"),
            price_currency=amount_match.group("currency"),
            advantages=None,
            disadvantages=None,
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
            price=None,
            price_value=None,
            price_currency=None,
            advantages=None,
            disadvantages=None,
            pros=None,
            cons=None,
            evidence_text=evidence_text,
            confidence=0.35,
            ambiguity_flag=True,
        )


ChunkExtractor = ExtractionAgent

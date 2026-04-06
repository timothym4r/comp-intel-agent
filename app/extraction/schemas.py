"""Schemas for structured extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingestion.models import ChunkRecord


class ExtractionCandidate(BaseModel):
    """Candidate record returned by an extractor before provenance is attached."""

    competitor_name: str | None = None
    feature_name: str | None = None
    price_value: float | str | None = None
    price_currency: str | None = None
    pros: list[str] | None = None
    cons: list[str] | None = None
    evidence_text: str = Field(min_length=1)
    confidence: float | None = None
    ambiguity_flag: bool = False

    model_config = ConfigDict(extra="forbid")

    @field_validator("competitor_name", "feature_name", "price_currency", mode="before")
    @classmethod
    def _normalize_nullable_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("pros", "cons", mode="before")
    @classmethod
    def _normalize_string_lists(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = " ".join(value.split()).strip()
            return [cleaned] if cleaned else None
        if isinstance(value, list):
            items = [" ".join(str(item).split()).strip() for item in value]
            filtered = [item for item in items if item]
            return filtered or None
        return None

    @field_validator("evidence_text")
    @classmethod
    def _normalize_evidence_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("evidence_text must not be blank")
        return cleaned


class CompetitiveIntelRecord(BaseModel):
    """Validated normalized competitor intelligence record."""

    competitor_name: str | None = None
    feature_name: str | None = None
    price_value: float | None = None
    price_currency: str | None = None
    pros: list[str] | None = None
    cons: list[str] | None = None

    evidence_text: str = Field(min_length=1)
    file_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    image_path: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    ambiguity_flag: bool

    model_config = ConfigDict(extra="forbid")

    @field_validator("competitor_name", "feature_name", "price_currency", mode="before")
    @classmethod
    def _normalize_nullable_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("pros", "cons", mode="before")
    @classmethod
    def _normalize_string_lists(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = " ".join(value.split()).strip()
            return [cleaned] if cleaned else None
        if isinstance(value, list):
            items = [" ".join(str(item).split()).strip() for item in value]
            filtered = [item for item in items if item]
            return filtered or None
        return None

    @field_validator("evidence_text")
    @classmethod
    def _normalize_evidence_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("evidence_text must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _ensure_substantive_or_ambiguous(self) -> "CompetitiveIntelRecord":
        has_signal = any(
            [
                self.competitor_name,
                self.feature_name,
                self.price_value is not None,
                self.price_currency,
                self.pros,
                self.cons,
            ]
        )
        if not has_signal and not self.ambiguity_flag:
            raise ValueError("record must include at least one extracted field or be marked ambiguous")
        return self


class LlmExtractionResponse(BaseModel):
    """Structured LLM response wrapper."""

    records: list[ExtractionCandidate] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ExtractionRunResult:
    """Summary of a full JSONL extraction run."""

    input_chunk_count: int
    output_record_count: int
    failed_chunk_count: int
    output_path: str


def build_record_from_candidate(chunk: ChunkRecord, candidate: ExtractionCandidate) -> CompetitiveIntelRecord:
    """Attach exact chunk provenance to a validated candidate."""
    return CompetitiveIntelRecord(
        competitor_name=candidate.competitor_name,
        feature_name=candidate.feature_name,
        price_value=candidate.price_value if isinstance(candidate.price_value, float) else candidate.price_value,
        price_currency=candidate.price_currency,
        pros=candidate.pros,
        cons=candidate.cons,
        evidence_text=candidate.evidence_text,
        file_name=chunk.file_name,
        page_number=chunk.page_number,
        chunk_id=chunk.chunk_id,
        image_path=chunk.image_path,
        confidence=1.0 if candidate.confidence is None else candidate.confidence,
        ambiguity_flag=candidate.ambiguity_flag,
    )

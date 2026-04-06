"""Schemas for structured extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingestion.models import ChunkRecord

PRICE_COMPONENT_PATTERN = re.compile(
    r"^\s*(?:(?P<currency>USD|EUR|GBP|JPY|CAD|AUD)\s+)?(?P<value>\d[\d,]*(?:\.\d+)?)\s*$",
    flags=re.IGNORECASE,
)

PUBLIC_RECORD_FIELDS = (
    "competitor_name",
    "feature_name",
    "price",
    "advantages",
    "disadvantages",
    "evidence_text",
    "file_name",
    "page_number",
    "chunk_id",
    "image_path",
    "confidence",
    "ambiguity_flag",
)


def _parse_price_components(price_text: str | None) -> tuple[float | None, str | None]:
    """Parse a public price string into normalized numeric components when possible."""
    if price_text is None:
        return None, None

    match = PRICE_COMPONENT_PATTERN.match(price_text)
    if match is None:
        return None, None

    raw_value = match.group("value").replace(",", "")
    try:
        parsed_value = float(raw_value)
    except ValueError:
        return None, None

    raw_currency = match.group("currency")
    return parsed_value, raw_currency.upper() if raw_currency else None


class ExtractionCandidate(BaseModel):
    """Candidate record returned by an extractor before provenance is attached."""

    competitor_name: str | None = None
    feature_name: str | None = None
    price: str | None = None
    price_value: float | str | None = None
    price_currency: str | None = None
    advantages: list[str] | None = None
    disadvantages: list[str] | None = None
    pros: list[str] | None = None
    cons: list[str] | None = None
    evidence_text: str = Field(min_length=1)
    confidence: float | None = None
    ambiguity_flag: bool = False

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _sync_alias_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value

        synchronized = dict(value)
        if synchronized.get("advantages") is None and synchronized.get("pros") is not None:
            synchronized["advantages"] = synchronized["pros"]
        if synchronized.get("pros") is None and synchronized.get("advantages") is not None:
            synchronized["pros"] = synchronized["advantages"]
        if synchronized.get("disadvantages") is None and synchronized.get("cons") is not None:
            synchronized["disadvantages"] = synchronized["cons"]
        if synchronized.get("cons") is None and synchronized.get("disadvantages") is not None:
            synchronized["cons"] = synchronized["disadvantages"]

        if synchronized.get("price") is None:
            price_value = synchronized.get("price_value")
            price_currency = synchronized.get("price_currency")
            if price_value is not None:
                synchronized["price"] = (
                    f"{price_currency} {price_value}".strip() if price_currency else str(price_value)
                )
        elif synchronized.get("price_value") is None:
            parsed_value, parsed_currency = _parse_price_components(synchronized.get("price"))
            synchronized["price_value"] = parsed_value
            if synchronized.get("price_currency") is None:
                synchronized["price_currency"] = parsed_currency
        return synchronized

    @field_validator("competitor_name", "feature_name", "price_currency", mode="before")
    @classmethod
    def _normalize_nullable_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("price", mode="before")
    @classmethod
    def _normalize_price_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("advantages", "disadvantages", "pros", "cons", mode="before")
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
    price: str | None = None
    price_value: float | None = None
    price_currency: str | None = None
    advantages: list[str] | None = None
    disadvantages: list[str] | None = None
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

    @model_validator(mode="before")
    @classmethod
    def _sync_alias_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value

        synchronized = dict(value)
        if synchronized.get("advantages") is None and synchronized.get("pros") is not None:
            synchronized["advantages"] = synchronized["pros"]
        if synchronized.get("pros") is None and synchronized.get("advantages") is not None:
            synchronized["pros"] = synchronized["advantages"]
        if synchronized.get("disadvantages") is None and synchronized.get("cons") is not None:
            synchronized["disadvantages"] = synchronized["cons"]
        if synchronized.get("cons") is None and synchronized.get("disadvantages") is not None:
            synchronized["cons"] = synchronized["disadvantages"]

        if synchronized.get("price") is None:
            price_value = synchronized.get("price_value")
            price_currency = synchronized.get("price_currency")
            if price_value is not None:
                synchronized["price"] = (
                    f"{price_currency} {price_value}".strip() if price_currency else str(price_value)
                )
        elif synchronized.get("price_value") is None:
            parsed_value, parsed_currency = _parse_price_components(synchronized.get("price"))
            synchronized["price_value"] = parsed_value
            if synchronized.get("price_currency") is None:
                synchronized["price_currency"] = parsed_currency
        return synchronized

    @field_validator("competitor_name", "feature_name", "price_currency", mode="before")
    @classmethod
    def _normalize_nullable_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("price", mode="before")
    @classmethod
    def _normalize_price_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).split()).strip()
        return cleaned or None

    @field_validator("advantages", "disadvantages", "pros", "cons", mode="before")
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
                self.price,
                self.price_value is not None,
                self.price_currency,
                self.advantages,
                self.disadvantages,
                self.pros,
                self.cons,
            ]
        )
        if not has_signal and not self.ambiguity_flag:
            raise ValueError("record must include at least one extracted field or be marked ambiguous")
        return self

    def to_public_dict(self) -> dict[str, Any]:
        """Return the public extraction artifact shape used by JSONL outputs and examples."""
        payload = self.model_dump(include=set(PUBLIC_RECORD_FIELDS))
        return payload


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
        price=candidate.price,
        price_value=candidate.price_value if isinstance(candidate.price_value, float) else candidate.price_value,
        price_currency=candidate.price_currency,
        advantages=candidate.advantages,
        disadvantages=candidate.disadvantages,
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

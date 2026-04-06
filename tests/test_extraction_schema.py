"""Tests for extraction schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.extraction.schemas import CompetitiveIntelRecord


def test_competitive_intel_record_normalizes_fields() -> None:
    """Validated records should normalize whitespace and simple list values."""
    record = CompetitiveIntelRecord(
        competitor_name="  Acme Corp  ",
        feature_name="  Workflow Automation ",
        price=" USD 49 ",
        advantages=[" fast setup ", " "],
        disadvantages=" limited reporting ",
        evidence_text="  Pro plan starts at USD 49. ",
        file_name="acme.pdf",
        page_number=2,
        chunk_id="acme_p2_c0",
        image_path="data/processed/pages/acme/page_0002.png",
        confidence=0.91,
        ambiguity_flag=False,
    )

    assert record.competitor_name == "Acme Corp"
    assert record.feature_name == "Workflow Automation"
    assert record.price == "USD 49"
    assert record.price_value == 49.0
    assert record.price_currency == "USD"
    assert record.advantages == ["fast setup"]
    assert record.disadvantages == ["limited reporting"]
    assert record.pros == ["fast setup"]
    assert record.cons == ["limited reporting"]
    assert record.evidence_text == "Pro plan starts at USD 49."

    public_payload = record.to_public_dict()
    assert public_payload["advantages"] == ["fast setup"]
    assert public_payload["disadvantages"] == ["limited reporting"]
    assert "pros" not in public_payload
    assert "cons" not in public_payload
    assert "price_value" not in public_payload
    assert "price_currency" not in public_payload


def test_competitive_intel_record_requires_signal_or_ambiguity() -> None:
    """Records with no extracted signal must be marked ambiguous."""
    with pytest.raises(ValidationError):
        CompetitiveIntelRecord(
            competitor_name=None,
            feature_name=None,
            price_value=None,
            price_currency=None,
            pros=None,
            cons=None,
            evidence_text="Only generic marketing copy.",
            file_name="acme.pdf",
            page_number=1,
            chunk_id="acme_p1_c0",
            image_path=None,
            confidence=0.4,
            ambiguity_flag=False,
        )

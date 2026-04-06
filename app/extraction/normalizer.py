"""Normalization helpers for extraction outputs."""

from __future__ import annotations

import re

from app.extraction.schemas import ExtractionCandidate

PRICE_NUMBER_PATTERN = re.compile(r"(?P<value>\d[\d,]*(?:\.\d+)?)")
INVALID_COMPETITOR_TERMS = {
    "moba",
    "sports",
    "hardcore genres",
    "hardcore genre",
    "casual games",
    "casual game",
    "apac",
    "mobile gaming",
    "revenue",
    "user spending",
    "market share",
    "genre",
    "genres",
    "category",
    "categories",
}
INVALID_FEATURE_TERMS = {
    "revenue growth",
    "total install growth",
    "user spending",
    "market share",
    "genre",
    "category",
    "downloads",
    "downloads",
    "retention",
    "dau",
    "mau",
    "ranking",
    "rankings",
    "monetization",
    "installs",
    "spending",
    "revenue",
}
NON_FEATURE_PATTERN = re.compile(
    r"\b(revenue|growth|installs?|spending|market share|retention|dau|mau|ranking|rankings|genre|category|kpi|metrics?)\b",
    flags=re.IGNORECASE,
)


def normalize_candidate(candidate: ExtractionCandidate) -> ExtractionCandidate:
    """Normalize an extraction candidate conservatively."""
    normalized_price_value = _normalize_price_value(candidate.price_value)
    normalized_price_currency = _normalize_currency(candidate.price_currency)
    normalized_advantages = _clean_string_list(candidate.advantages or candidate.pros)
    normalized_disadvantages = _clean_string_list(candidate.disadvantages or candidate.cons)
    return ExtractionCandidate(
        competitor_name=_normalize_competitor_name(candidate.competitor_name),
        feature_name=_normalize_feature_name(candidate.feature_name),
        price=_normalize_price_text(candidate.price, normalized_price_value, normalized_price_currency),
        price_value=normalized_price_value,
        price_currency=normalized_price_currency,
        advantages=normalized_advantages,
        disadvantages=normalized_disadvantages,
        pros=normalized_advantages,
        cons=normalized_disadvantages,
        evidence_text=_clean_required_text(candidate.evidence_text),
        confidence=_normalize_confidence(candidate.confidence),
        ambiguity_flag=bool(candidate.ambiguity_flag),
    )


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split()).strip()
    return cleaned or None


def _normalize_competitor_name(value: str | None) -> str | None:
    cleaned = _clean_text(value)
    if cleaned is None:
        return None
    if cleaned.lower() in INVALID_COMPETITOR_TERMS:
        return None
    return cleaned


def _normalize_feature_name(value: str | None) -> str | None:
    cleaned = _clean_text(value)
    if cleaned is None:
        return None
    lowered = cleaned.lower()
    if lowered in INVALID_FEATURE_TERMS:
        return None
    if NON_FEATURE_PATTERN.fullmatch(cleaned):
        return None
    return cleaned


def _clean_required_text(value: str) -> str:
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError("evidence_text must not be blank after normalization")
    return cleaned


def _clean_string_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    cleaned = [_clean_text(value) for value in values]
    filtered = [value for value in cleaned if value]
    return filtered or None


def _normalize_currency(value: str | None) -> str | None:
    cleaned = _clean_text(value)
    if cleaned is None:
        return None

    upper = cleaned.upper()
    if upper in {"USD", "EUR", "GBP", "JPY", "CAD", "AUD"}:
        return upper

    normalized_map = {
        "US DOLLAR": "USD",
        "US DOLLARS": "USD",
        "EURO": "EUR",
        "EUROS": "EUR",
        "POUND": "GBP",
        "POUNDS": "GBP",
        "POUND STERLING": "GBP",
        "YEN": "JPY",
        "JAPANESE YEN": "JPY",
        "CANADIAN DOLLAR": "CAD",
        "AUSTRALIAN DOLLAR": "AUD",
    }
    if upper in normalized_map:
        return normalized_map[upper]

    # Bare symbols are too ambiguous to normalize safely.
    if upper in {"$", "€", "£", "¥"}:
        return None
    return None


def _normalize_price_value(value: float | str | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    match = PRICE_NUMBER_PATTERN.search(str(value))
    if match is None:
        return None

    numeric_text = match.group("value").replace(",", "")
    try:
        return float(numeric_text)
    except ValueError:
        return None


def _normalize_price_text(value: str | None, price_value: float | None, price_currency: str | None) -> str | None:
    cleaned = _clean_text(value)
    if cleaned is not None:
        return cleaned
    if price_value is None:
        return None
    normalized_value = f"{price_value:g}"
    return f"{price_currency} {normalized_value}".strip() if price_currency else normalized_value


def _normalize_confidence(value: float | None) -> float:
    if value is None:
        return 0.5
    return max(0.0, min(1.0, float(value)))

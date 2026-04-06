"""Lightweight routing between SQL and RAG question-answering paths."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

SQL_PATTERNS = [
    re.compile(r"\bhow many\b", flags=re.IGNORECASE),
    re.compile(r"\bcount\b", flags=re.IGNORECASE),
    re.compile(r"\blist\b", flags=re.IGNORECASE),
    re.compile(r"\bshow\b", flags=re.IGNORECASE),
    re.compile(r"\bwhich competitors?\b", flags=re.IGNORECASE),
    re.compile(r"\bwhich features?\b", flags=re.IGNORECASE),
    re.compile(r"\bprice|pricing|cost|costs\b", flags=re.IGNORECASE),
    re.compile(r"\bcompare|highest|lowest|average|min|max\b", flags=re.IGNORECASE),
    re.compile(r"\brows?|records?|entries\b", flags=re.IGNORECASE),
]
RAG_PATTERNS = [
    re.compile(r"\bsummarize|summary\b", flags=re.IGNORECASE),
    re.compile(r"\bexplain|why|how does\b", flags=re.IGNORECASE),
    re.compile(r"\btrend|outlook|forecast|theme\b", flags=re.IGNORECASE),
    re.compile(r"\bwhat does the report say\b", flags=re.IGNORECASE),
    re.compile(r"\baccording to\b", flags=re.IGNORECASE),
    re.compile(r"\bevidence|takeaways?|insights?\b", flags=re.IGNORECASE),
]


@dataclass(frozen=True)
class RoutingDecision:
    """Result of routing a question to SQL or RAG."""

    selected_mode: AskMode
    confidence: float
    reason: str
    clarification_suggested: bool = False


class AskMode(str, Enum):
    """Supported ask routing modes."""

    rag = "rag"
    sql = "sql"


class AskRouter:
    """Route user questions to either the SQL or RAG path."""

    def route(self, question: str) -> RoutingDecision:
        """Choose the answer mode using simple, explicit heuristics."""
        sql_score = sum(1 for pattern in SQL_PATTERNS if pattern.search(question))
        rag_score = sum(1 for pattern in RAG_PATTERNS if pattern.search(question))

        if sql_score >= rag_score + 1 and sql_score > 0:
            return RoutingDecision(
                selected_mode=AskMode.sql,
                confidence=min(0.95, 0.55 + (0.1 * sql_score)),
                reason="The question looks structured and table-oriented, so SQL is the safer first path.",
            )

        if rag_score > sql_score:
            return RoutingDecision(
                selected_mode=AskMode.rag,
                confidence=min(0.95, 0.6 + (0.08 * rag_score)),
                reason="The question looks open-ended or document-focused, so RAG is the better fit.",
            )

        return RoutingDecision(
            selected_mode=AskMode.rag,
            confidence=0.4,
            reason="Routing confidence was low, so the request defaulted to RAG as the safer fallback.",
            clarification_suggested=True,
        )

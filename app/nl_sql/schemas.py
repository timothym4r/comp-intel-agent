"""Schemas for the NL-to-SQL layer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SqlQueryPlan(BaseModel):
    """Planner output before validation and execution."""

    generated_sql: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    failure_reason: str | None = None

    model_config = ConfigDict(extra="forbid")


class NlSqlResponse(BaseModel):
    """Response returned by the NL-to-SQL service."""

    question: str
    generated_sql: str | None = None
    validated_sql: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    answer: str
    success: bool

    model_config = ConfigDict(extra="forbid")

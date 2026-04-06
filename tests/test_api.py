"""Tests for FastAPI endpoints."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.router import create_app
from app.nl_sql.schemas import NlSqlResponse
from app.services.rag_schemas import RagQueryResponse


def test_health_endpoint_returns_ok() -> None:
    """The health endpoint should return a basic service status payload."""
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_endpoint_routes_structured_question_to_sql() -> None:
    """The unified ask endpoint should choose SQL for structured questions."""

    class StubSqlService:
        def answer_question(self, question: str) -> NlSqlResponse:
            return NlSqlResponse(
                question=question,
                generated_sql="SELECT 1 AS result_count",
                validated_sql="SELECT 1 AS result_count",
                rows=[{"result_count": 1}],
                answer="The query result is result_count = 1.",
                success=True,
            )

    class StubRagService:
        def answer_question(self, question: str, top_k: int | None = None) -> RagQueryResponse:
            return RagQueryResponse(
                question=question,
                answer="rag-answer",
                uncertainty_flag=False,
                retrieved_chunks=[],
                citations=[],
            )

    app = create_app()
    app.state.services = SimpleNamespace(
        ingestion=None,
        extraction=None,
        indexer=None,
        nl_sql=StubSqlService(),
        rag=StubRagService(),
    )
    client = TestClient(app)

    response = client.post("/ask", json={"question": "Show documents"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["selected_mode"] == "sql"
    assert payload["sql_response"]["generated_sql"] == "SELECT 1 AS result_count"
    assert payload["rag_response"] is None

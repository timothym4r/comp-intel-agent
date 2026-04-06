"""Tests for SQLite schema initialization."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.db.init_db import initialize_database


def test_initialize_database_creates_expected_tables(temp_settings) -> None:
    """Database initialization should create the project tables."""
    initialize_database(temp_settings)

    database_path = Path(temp_settings.sqlite_url.replace("sqlite:///", "", 1))
    assert database_path.exists()

    with sqlite3.connect(database_path) as connection:
        table_names = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }

    assert "document_chunks" in table_names
    assert "competitor_insights" in table_names

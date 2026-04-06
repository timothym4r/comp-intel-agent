"""Application settings loader."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CIA_",
        extra="ignore",
    )

    app_name: str = "Competitive Intelligence Agent"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    sqlite_url: str = "sqlite:///./data/competitive_intel.db"
    chroma_persist_directory: str = "./data/chroma"
    chroma_collection_name: str = "competitive_documents"
    raw_data_directory: str = "./data/raw"
    processed_data_directory: str = "./data/processed"
    chunks_output_path: str = "./data/processed/chunks.jsonl"
    processed_pages_directory: str = "./data/processed/pages"
    extractions_output_path: str = "./data/processed/extractions.jsonl"
    retrieval_collection_name: str = "document_chunks"
    retrieval_default_top_k: int = Field(default=8, ge=1, le=20)
    embedding_provider: str = "openai_compatible"
    embedding_model: str | None = "text-embedding-3-small"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_dimension: int = Field(default=1536, ge=64, le=3072)
    rag_provider: str = "openai_compatible"
    rag_model: str | None = None
    rag_base_url: str | None = None
    rag_api_key: str | None = None
    nl_sql_provider: str = "openai_compatible"
    nl_sql_model: str | None = None
    nl_sql_base_url: str | None = None
    nl_sql_api_key: str | None = None
    nl_sql_max_rows: int = Field(default=25, ge=1, le=200)
    ingestion_chunk_size: int = Field(default=1200, ge=200, le=5000)
    ingestion_chunk_overlap: int = Field(default=150, ge=0, le=1000)
    ingestion_render_dpi: int = Field(default=144, ge=72, le=600)
    extraction_max_records_per_chunk: int = Field(default=8, ge=1, le=20)
    auto_load_sqlite_after_extract: bool = True

    openai_base_url: str | None = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    openai_model: str | None = "gpt-5.4-mini"
    request_timeout_seconds: float = Field(default=30.0, gt=0)

    def ensure_directories(self) -> None:
        """Ensure local persistence directories exist."""
        Path(self.chroma_persist_directory).mkdir(parents=True, exist_ok=True)
        Path(self.raw_data_directory).mkdir(parents=True, exist_ok=True)
        Path(self.processed_data_directory).mkdir(parents=True, exist_ok=True)
        Path(self.processed_pages_directory).mkdir(parents=True, exist_ok=True)
        if self.sqlite_url.startswith("sqlite:///"):
            database_path = Path(self.sqlite_url.replace("sqlite:///", "", 1))
            database_path.parent.mkdir(parents=True, exist_ok=True)
        Path(self.chunks_output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.extractions_output_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings

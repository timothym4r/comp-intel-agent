"""Simple service container."""

from dataclasses import dataclass

from app.core.config import Settings
from app.extraction.service import ExtractionService
from app.ingestion.service import IngestionService
from app.nl_sql.service import NaturalLanguageSqlService
from app.retrieval.indexer import ChunkIndexer
from app.services.rag_service import RagService


@dataclass(frozen=True)
class ServiceContainer:
    """Lightweight application service registry."""

    ingestion: IngestionService
    extraction: ExtractionService
    indexer: ChunkIndexer
    nl_sql: NaturalLanguageSqlService
    rag: RagService


def build_service_container(settings: Settings | None = None) -> ServiceContainer:
    """Build placeholder services for app wiring."""
    return ServiceContainer(
        ingestion=IngestionService(settings=settings),
        extraction=ExtractionService(settings=settings),
        indexer=ChunkIndexer(settings=settings),
        nl_sql=NaturalLanguageSqlService(settings=settings),
        rag=RagService(settings=settings),
    )

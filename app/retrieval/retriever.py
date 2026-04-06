"""Natural language chunk retrieval."""

from app.core.config import Settings, get_settings
from app.retrieval.embedder import build_embedder
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.store import ChromaChunkStore


class ChunkRetriever:
    """Retrieve top-k chunks from ChromaDB."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = ChromaChunkStore(
            persist_directory=self.settings.chroma_persist_directory,
            collection_name=self.settings.retrieval_collection_name,
            embedder=build_embedder(self.settings),
        )

    def retrieve(self, query_text: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a natural-language query."""
        resolved_top_k = top_k or self.settings.retrieval_default_top_k
        return self.store.query(query_text=query_text, top_k=resolved_top_k)

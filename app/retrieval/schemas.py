"""Schemas for retrieval outputs."""

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Retrieved grounded chunk result."""

    chunk_id: str
    file_name: str
    page_number: int = Field(ge=1)
    source_path: str
    image_path: str | None = None
    text: str
    distance: float

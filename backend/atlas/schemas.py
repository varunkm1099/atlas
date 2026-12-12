"""Domain objects shared by ingestion, retrieval and the API."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Modality(StrEnum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class ParsedImage(BaseModel):
    """An image found inside a document (or a standalone image file)."""

    asset_path: str  # path relative to settings.assets_dir
    page: int | None = None
    context: str = ""  # nearby text / alt text: helps captioning and retrieval
    ocr_text: str = ""  # text read from the image by local OCR
    caption: str = ""  # VLM caption (filled at ingestion if an LLM is configured)


class Section(BaseModel):
    """A structural unit of a document: text under a heading path."""

    heading_path: list[str] = Field(default_factory=list)
    text: str
    page: int | None = None
    modality: Modality = Modality.TEXT


class ParsedDocument(BaseModel):
    doc_id: str
    source: str  # relative path / URI
    title: str
    mime: str
    sections: list[Section]
    images: list[ParsedImage] = Field(default_factory=list)
    allowed_groups: list[str] = Field(default_factory=lambda: ["everyone"])
    content_hash: str = ""


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    title: str
    text: str  # what the user sees / LLM reads
    embed_text: str  # what we embed (breadcrumb + optional context + text)
    modality: Modality = Modality.TEXT
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    image_path: str | None = None
    allowed_groups: list[str] = Field(default_factory=lambda: ["everyone"])
    ordinal: int = 0


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    title: str
    text: str
    modality: Modality
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    image_path: str | None = None
    fusion_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    snippet: str
    modality: Modality
    page: int | None = None
    image_url: str | None = None
    score: float | None = None

"""Centralised, typed configuration (12-factor: everything comes from env / .env)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["gemini", "groq", "ollama", "openai_compatible", "fake"]

# OpenAI-compatible endpoints of the free providers we support.
PROVIDER_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Storage -----------------------------------------------------------
    database_url: str = "postgresql+asyncpg://atlas:atlas@localhost:5432/atlas"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = "atlas_chunks"
    cache_collection: str = "atlas_semantic_cache"
    data_dir: Path = Path("../data")
    assets_dir: Path = Path("../data/assets")  # extracted images live here

    # --- Auth --------------------------------------------------------------
    jwt_secret: str = "change-me-in-prod-please-32-bytes-min!"
    jwt_ttl_minutes: int = 60 * 8

    # --- Local models (ONNX via fastembed; all free, CPU-friendly) ----------
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    image_model: str = "Qdrant/clip-ViT-B-32-vision"
    image_text_model: str = "Qdrant/clip-ViT-B-32-text"  # same latent space as image_model
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"  # evals/results/reranker_comparison.md
    models_cache_dir: Path | None = None

    # --- LLM (any OpenAI-compatible endpoint) -------------------------------
    llm_provider: LLMProvider = "gemini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gemini-2.5-flash"  # answer generation (multimodal)
    llm_fast_model: str = "gemini-2.5-flash-lite"  # routing / rewriting / judging
    llm_vision: bool = True  # can the answer model look at retrieved images?
    llm_timeout_s: float = 60.0
    llm_max_concurrency: int = 4  # protects free-tier rate limits

    # --- Retrieval ------------------------------------------------------------
    chunk_tokens: int = 350
    chunk_overlap_tokens: int = 50
    prefetch_k: int = 30  # candidates per retriever before fusion
    rerank_candidates: int = 20  # fused candidates sent to the cross-encoder (CPU budget)
    rerank_k: int = 6  # chunks handed to the LLM
    image_k: int = 3  # max images handed to the LLM
    relevance_threshold: float = Field(
        default=-6.5, description="Cross-encoder logit below which a chunk is irrelevant"
    )
    max_retrieval_retries: int = 1
    contextual_enrichment: bool = False  # LLM-written chunk context (costs calls)
    ocr_images: bool = True  # local OCR on every image (free, offline)
    caption_images: bool = True  # VLM captions at ingestion when an LLM is configured

    # --- Semantic cache -----------------------------------------------------
    cache_enabled: bool = True
    cache_similarity: float = 0.95
    cache_ttl_hours: int = 24

    # --- Guardrails -----------------------------------------------------------
    pii_redaction: bool = True
    rate_limit_per_minute: int = 30

    @property
    def resolved_llm_base_url(self) -> str | None:
        return self.llm_base_url or PROVIDER_BASE_URLS.get(self.llm_provider)


@lru_cache
def get_settings() -> Settings:
    return Settings()

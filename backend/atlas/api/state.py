"""Process-wide singletons wired at start-up (dependency container)."""

from __future__ import annotations

from dataclasses import dataclass

from atlas.agent.graph import AgentDeps
from atlas.ingestion.pipeline import IngestionPipeline
from atlas.llm.client import LLMClient
from atlas.models.encoders import Encoders
from atlas.retrieval.cache import SemanticCache
from atlas.retrieval.retriever import Retriever
from atlas.retrieval.store import VectorStore


@dataclass
class AppState:
    store: VectorStore
    encoders: Encoders
    llm: LLMClient
    retriever: Retriever
    cache: SemanticCache
    pipeline: IngestionPipeline
    graph: object
    deps: AgentDeps


_state: AppState | None = None


def set_state(s: AppState) -> None:
    global _state
    _state = s


def get_state() -> AppState:
    assert _state is not None, "app not initialised"
    return _state

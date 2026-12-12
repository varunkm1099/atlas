"""Retriever = multi-query hybrid search -> dedupe -> cross-encoder rerank.

Kept free of any LLM call so it is cheap, deterministic and can be evaluated in CI
without an API key.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from atlas.config import Settings, get_settings
from atlas.models.encoders import Encoders, get_encoders
from atlas.retrieval.store import VectorStore
from atlas.schemas import Modality, RetrievedChunk


@dataclass
class RetrievalConfig:
    """Switches used by the eval harness to run ablations."""

    use_dense: bool = True
    use_sparse: bool = True
    use_images: bool = True
    use_rerank: bool = True


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: int = 0


class Retriever:
    def __init__(self, store: VectorStore, encoders: Encoders | None = None,
                 settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self.store = store
        self.enc = encoders or get_encoders()

    async def retrieve(
        self,
        queries: Sequence[str],
        groups: Sequence[str],
        *,
        rerank_query: str | None = None,
        top_k: int | None = None,
        cfg: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        cfg = cfg or RetrievalConfig()
        top_k = top_k or self.s.rerank_k
        timings: dict[str, float] = {}
        pool: dict[str, RetrievedChunk] = {}

        for q in dict.fromkeys(q for q in queries if q.strip()):  # ordered dedupe
            t0 = time.perf_counter()
            vecs = await self.enc.aembed_query(q)
            timings["embed"] = timings.get("embed", 0) + (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            hits = await self.store.hybrid_search(
                dense=vecs["dense"] if cfg.use_dense else None,
                sparse=vecs["sparse"] if cfg.use_sparse else None,
                clip_text=vecs["clip"] if cfg.use_images else None,
                groups=groups,
                limit=self.s.prefetch_k,
                prefetch_k=self.s.prefetch_k,
                image_k=self.s.image_k,
            )
            timings["search"] = timings.get("search", 0) + (time.perf_counter() - t0) * 1000
            for h in hits:
                if h.chunk_id not in pool or h.fusion_score > pool[h.chunk_id].fusion_score:
                    pool[h.chunk_id] = h

        candidates = sorted(pool.values(), key=lambda c: c.fusion_score, reverse=True)
        if cfg.use_rerank and candidates:
            candidates = candidates[: self.s.rerank_candidates]
            t0 = time.perf_counter()
            rq = rerank_query or queries[0]
            scores = await self.enc.arerank(rq, [self._rerank_text(c) for c in candidates])
            for c, s in zip(candidates, scores, strict=True):
                c.rerank_score = s
            candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            timings["rerank"] = (time.perf_counter() - t0) * 1000
        else:
            candidates.sort(key=lambda c: c.fusion_score, reverse=True)

        return RetrievalResult(chunks=self._select(candidates, top_k), timings_ms=timings,
                               candidates=len(pool))

    def _select(self, ranked: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Top-k overall, but cap images so they don't crowd out text evidence."""
        out: list[RetrievedChunk] = []
        n_img = 0
        for c in ranked:
            if c.modality == Modality.IMAGE:
                if n_img >= self.s.image_k:
                    continue
                n_img += 1
            out.append(c)
            if len(out) >= top_k:
                break
        return out

    @staticmethod
    def _rerank_text(c: RetrievedChunk) -> str:
        crumb = " > ".join([c.title, *[h for h in c.heading_path if h != c.title]])
        return f"{crumb}\n{c.text[:1200]}"  # cross-encoder cost grows with length

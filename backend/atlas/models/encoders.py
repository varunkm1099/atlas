"""Local model zoo: dense text, sparse (BM25), CLIP image/text and cross-encoder reranker.

Design notes
------------
* All models are ONNX (fastembed): no PyTorch, ~10x smaller Docker image, fast on CPU.
* Models are lazily loaded singletons: the API process pays the load cost once and
  tests that do not need a model never load it.
* Inference is CPU-bound, so async callers go through ``run_in_threadpool`` to keep the
  event loop responsive.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np
from starlette.concurrency import run_in_threadpool

from atlas.config import Settings, get_settings


class Encoders:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._lock = threading.Lock()
        self._cache_dir = str(self.s.models_cache_dir) if self.s.models_cache_dir else None

    # ---- lazy model handles --------------------------------------------------
    @cached_property
    def dense(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self.s.dense_model, cache_dir=self._cache_dir)

    @cached_property
    def sparse(self):
        from fastembed import SparseTextEmbedding

        return SparseTextEmbedding(self.s.sparse_model, cache_dir=self._cache_dir)

    @cached_property
    def image(self):
        from fastembed import ImageEmbedding

        return ImageEmbedding(self.s.image_model, cache_dir=self._cache_dir)

    @cached_property
    def image_text(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self.s.image_text_model, cache_dir=self._cache_dir)

    @cached_property
    def reranker(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(self.s.reranker_model, cache_dir=self._cache_dir)

    @cached_property
    def dense_dim(self) -> int:
        return len(self.embed_dense(["dim probe"])[0])

    @cached_property
    def image_dim(self) -> int:
        return len(self.embed_image_queries(["dim probe"])[0])

    # ---- sync API (used by the ingestion worker) ------------------------------
    def embed_dense(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self.dense.embed(list(texts), batch_size=32)]

    def embed_dense_query(self, text: str) -> list[float]:
        # bge models use an instruction prefix for queries; fastembed handles it.
        return next(iter(self.dense.query_embed(text))).tolist()

    def embed_sparse(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        return [
            (e.indices.tolist(), e.values.tolist())
            for e in self.sparse.embed(list(texts), batch_size=32)
        ]

    def embed_sparse_query(self, text: str) -> tuple[list[int], list[float]]:
        e = next(iter(self.sparse.query_embed(text)))
        return e.indices.tolist(), e.values.tolist()

    def embed_images(self, paths: Sequence[Path | str]) -> list[list[float]]:
        return [v.tolist() for v in self.image.embed([str(p) for p in paths], batch_size=8)]

    def embed_image_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Text -> CLIP space, so text queries can find images."""
        return [v.tolist() for v in self.image_text.embed(list(texts))]

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        return [float(s) for s in self.reranker.rerank(query, list(docs), batch_size=16)]

    # ---- async wrappers (used by the API) ------------------------------------
    async def aembed_query(self, text: str) -> dict:
        """All query-side vectors in one threadpool hop."""

        def _work() -> dict:
            idx, val = self.embed_sparse_query(text)
            return {
                "dense": self.embed_dense_query(text),
                "sparse": (idx, val),
                "clip": self.embed_image_queries([text])[0],
            }

        return await run_in_threadpool(_work)

    async def arerank(self, query: str, docs: Sequence[str]) -> list[float]:
        return await run_in_threadpool(self.rerank, query, docs)

    async def aembed_image_file(self, path: Path | str) -> list[float]:
        return (await run_in_threadpool(self.embed_images, [path]))[0]

    def warmup(self) -> None:
        """Load every model up-front (called on API start-up, not in tests)."""
        _ = (self.dense_dim, self.image_dim)
        self.embed_sparse_query("warmup")
        self.rerank("warmup", ["warmup"])


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a), np.asarray(b)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))


_encoders: Encoders | None = None


def get_encoders() -> Encoders:
    global _encoders
    if _encoders is None:
        _encoders = Encoders()
    return _encoders

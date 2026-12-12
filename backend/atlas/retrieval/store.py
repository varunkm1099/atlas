"""Qdrant vector store: one collection, three named vectors per point.

    text   dense  (bge-small, cosine)    semantic similarity
    bm25   sparse (IDF modifier)         exact keywords, codes, acronyms, error ids
    image  dense  (CLIP, cosine)         images; queried with CLIP *text* vectors
                                          (text->image) or image vectors (image->image)

Hybrid search runs server-side in one round trip with the Query API: three
prefetches -> Reciprocal Rank Fusion. The ACL filter is applied *inside every
prefetch*, so unauthorised chunks are never candidates (not post-filtered).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient, models

from atlas.config import Settings, get_settings
from atlas.schemas import Chunk, Modality, RetrievedChunk

log = logging.getLogger(__name__)

DENSE, SPARSE, IMAGE = "text", "bm25", "image"


def acl_filter(groups: Sequence[str], extra: models.Filter | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="allowed_groups", match=models.MatchAny(any=list({*groups, "everyone"}))
        )
    ]
    if extra and extra.must:
        must.extend(extra.must)  # type: ignore[arg-type]
    return models.Filter(must=must)


class VectorStore:
    def __init__(self, settings: Settings | None = None,
                 client: AsyncQdrantClient | None = None) -> None:
        self.s = settings or get_settings()
        self.client = client or AsyncQdrantClient(url=self.s.qdrant_url,
                                                  api_key=self.s.qdrant_api_key, timeout=30)
        self.name = self.s.collection

    async def ensure_collection(self, dense_dim: int, image_dim: int) -> None:
        if await self.client.collection_exists(self.name):
            return
        await self.client.create_collection(
            self.name,
            vectors_config={
                DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
                IMAGE: models.VectorParams(size=image_dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            # int8 scalar quantisation: ~4x less RAM, rescoring keeps accuracy.
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8,
                                                       always_ram=True)
            ),
        )
        for field, schema in [
            ("allowed_groups", models.PayloadSchemaType.KEYWORD),
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("modality", models.PayloadSchemaType.KEYWORD),
            ("source", models.PayloadSchemaType.KEYWORD),
        ]:
            await self.client.create_payload_index(self.name, field, field_schema=schema)
        log.info("created collection", extra={"extra": {"collection": self.name}})

    async def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[tuple[list[int], list[float]]],
        image_vectors: dict[str, list[float]] | None = None,
    ) -> None:
        image_vectors = image_vectors or {}
        points = []
        for c, d, (idx, val) in zip(chunks, dense, sparse, strict=True):
            vec: dict = {DENSE: d, SPARSE: models.SparseVector(indices=idx, values=val)}
            if c.chunk_id in image_vectors:
                vec[IMAGE] = image_vectors[c.chunk_id]
            points.append(
                models.PointStruct(
                    id=c.chunk_id,
                    vector=vec,
                    payload=c.model_dump(mode="json", exclude={"embed_text"}),
                )
            )
        for i in range(0, len(points), 128):
            await self.client.upsert(self.name, points=points[i : i + 128], wait=True)

    async def delete_document(self, doc_id: str) -> None:
        await self.client.delete(
            self.name,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(
                    key="doc_id", match=models.MatchValue(value=doc_id))])
            ),
            wait=True,
        )

    async def hybrid_search(
        self,
        *,
        dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None,
        clip_text: list[float] | None,
        groups: Sequence[str],
        limit: int,
        prefetch_k: int,
        image_k: int = 5,
        extra_filter: models.Filter | None = None,
    ) -> list[RetrievedChunk]:
        flt = acl_filter(groups, extra_filter)
        prefetch: list[models.Prefetch] = []
        if dense is not None:
            prefetch.append(models.Prefetch(query=dense, using=DENSE, limit=prefetch_k,
                                            filter=flt))
        if sparse is not None and sparse[0]:
            prefetch.append(models.Prefetch(
                query=models.SparseVector(indices=sparse[0], values=sparse[1]),
                using=SPARSE, limit=prefetch_k, filter=flt,
            ))
        if clip_text is not None:
            # Only a few image candidates: CLIP text->image scores are noisy, and the
            # reranker gets the final say using the image caption text.
            prefetch.append(models.Prefetch(query=clip_text, using=IMAGE, limit=image_k,
                                            filter=flt))
        res = await self.client.query_points(
            self.name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [self._to_retrieved(p) for p in res.points]

    async def image_search(self, image_vector: list[float], groups: Sequence[str],
                           limit: int = 8) -> list[RetrievedChunk]:
        """Image -> image (reverse image search)."""
        res = await self.client.query_points(
            self.name, query=image_vector, using=IMAGE, limit=limit,
            query_filter=acl_filter(groups), with_payload=True,
        )
        return [self._to_retrieved(p) for p in res.points]

    async def get_document_chunks(self, doc_id: str, groups: Sequence[str],
                                  limit: int = 200) -> list[RetrievedChunk]:
        flt = acl_filter(groups, models.Filter(must=[
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]))
        points, _ = await self.client.scroll(self.name, scroll_filter=flt, limit=limit,
                                             with_payload=True)
        out = [self._to_retrieved(p) for p in points]
        return sorted(out, key=lambda c: (c.page or 0, c.chunk_id))

    async def count(self) -> int:
        if not await self.client.collection_exists(self.name):
            return 0
        return (await self.client.count(self.name, exact=True)).count

    @staticmethod
    def _to_retrieved(p) -> RetrievedChunk:
        pl = p.payload or {}
        return RetrievedChunk(
            chunk_id=str(p.id),
            doc_id=pl.get("doc_id", ""),
            source=pl.get("source", ""),
            title=pl.get("title", ""),
            text=pl.get("text", ""),
            modality=Modality(pl.get("modality", "text")),
            heading_path=pl.get("heading_path", []),
            page=pl.get("page"),
            image_path=pl.get("image_path"),
            fusion_score=float(getattr(p, "score", 0.0) or 0.0),
        )

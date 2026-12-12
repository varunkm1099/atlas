"""Semantic answer cache (in Qdrant, no extra infra).

Correctness rules that make this safe in an enterprise setting:
1. **ACL-scoped**: the cache key includes a hash of the user's groups, so an answer built
   from HR-only documents is never served to an engineer who asks the same question.
2. **Source-invalidated**: each entry stores the doc_ids it cited; re-ingesting or deleting
   a document evicts every cached answer that relied on it (no stale answers).
3. **TTL**: entries expire after ``cache_ttl_hours`` regardless.
4. Only first-turn questions are cached (follow-ups depend on chat history).
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Sequence

from qdrant_client import AsyncQdrantClient, models

from atlas.config import Settings, get_settings


def acl_key(groups: Sequence[str]) -> str:
    return hashlib.sha1("|".join(sorted({*groups, "everyone"})).encode()).hexdigest()[:16]


class SemanticCache:
    def __init__(self, client: AsyncQdrantClient, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self.client = client
        self.name = self.s.cache_collection

    async def ensure(self, dim: int) -> None:
        if await self.client.collection_exists(self.name):
            return
        await self.client.create_collection(
            self.name, vectors_config=models.VectorParams(size=dim,
                                                          distance=models.Distance.COSINE))
        for f, t in [("acl_key", models.PayloadSchemaType.KEYWORD),
                     ("doc_ids", models.PayloadSchemaType.KEYWORD),
                     ("created_at", models.PayloadSchemaType.FLOAT)]:
            await self.client.create_payload_index(self.name, f, field_schema=t)

    async def lookup(self, vector: list[float], groups: Sequence[str]) -> dict | None:
        if not self.s.cache_enabled:
            return None
        min_ts = time.time() - self.s.cache_ttl_hours * 3600
        res = await self.client.query_points(
            self.name, query=vector, limit=1, with_payload=True,
            score_threshold=self.s.cache_similarity,
            query_filter=models.Filter(must=[
                models.FieldCondition(key="acl_key", match=models.MatchValue(
                    value=acl_key(groups))),
                models.FieldCondition(key="created_at", range=models.Range(gte=min_ts)),
            ]),
        )
        if not res.points:
            return None
        return {**(res.points[0].payload or {}), "similarity": res.points[0].score}

    async def store(self, vector: list[float], groups: Sequence[str], question: str,
                    answer: str, citations: list[dict]) -> None:
        if not self.s.cache_enabled:
            return
        await self.client.upsert(self.name, points=[models.PointStruct(
            id=str(uuid.uuid4()), vector=vector,
            payload={"acl_key": acl_key(groups), "question": question, "answer": answer,
                     "citations": citations, "created_at": time.time(),
                     "doc_ids": sorted({c["doc_id"] for c in citations})},
        )])

    async def invalidate_doc(self, doc_id: str) -> None:
        if not await self.client.collection_exists(self.name):
            return
        await self.client.delete(self.name, points_selector=models.FilterSelector(
            filter=models.Filter(must=[models.FieldCondition(
                key="doc_ids", match=models.MatchValue(value=doc_id))])))

    async def clear(self) -> None:
        if await self.client.collection_exists(self.name):
            await self.client.delete_collection(self.name)

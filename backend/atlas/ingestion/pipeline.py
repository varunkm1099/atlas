"""Ingestion pipeline: load -> redact -> caption images -> chunk -> (enrich) -> embed -> index.

Idempotent and incremental:
* A document whose content hash is unchanged is skipped (no re-embedding cost).
* A changed document has its old points deleted before new ones are written, so stale
  chunks never survive an edit.
* Chunk ids are deterministic, so a retried job overwrites instead of duplicating.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from atlas.config import Settings, get_settings
from atlas.db.models import Document
from atlas.guardrails.checks import redact_pii
from atlas.ingestion.chunking import chunk_document, image_chunks
from atlas.ingestion.loaders import IMAGE_EXTS, SUPPORTED_EXTS, file_hash, load_document
from atlas.llm import prompts
from atlas.llm.client import LLMClient, LLMUnavailable, get_llm, image_part
from atlas.models.encoders import Encoders, get_encoders
from atlas.models.ocr import ocr_image
from atlas.retrieval.cache import SemanticCache
from atlas.retrieval.store import VectorStore
from atlas.schemas import Chunk, Modality, ParsedDocument

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ ACLs ---
def load_acl_rules(root: Path) -> list[tuple[str, list[str]]]:
    """``acl.json`` at the corpus root maps glob patterns to groups, first match wins:
    {"hr/**": ["hr", "leadership"], "engineering/**": ["engineering"], "**": ["everyone"]}
    In a real deployment this comes from the source system (Drive/Confluence permissions).
    """
    f = root / "acl.json"
    if not f.exists():
        return [("**", ["everyone"])]
    return list(json.loads(f.read_text()).items())


def groups_for(rel_path: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    for pattern, groups in rules:
        if fnmatch.fnmatch(rel_path, pattern):
            return groups
    return ["everyone"]


@dataclass
class IngestStats:
    source: str
    status: str = "indexed"  # indexed | unchanged | deleted | failed
    chunks: int = 0
    images: int = 0
    pii_redactions: dict[str, int] = field(default_factory=dict)
    llm_calls: int = 0
    seconds: float = 0.0


class IngestionPipeline:
    def __init__(self, store: VectorStore, encoders: Encoders | None = None,
                 llm: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self.store = store
        self.enc = encoders or get_encoders()
        self.llm = llm or get_llm()
        self.root = Path(self.s.data_dir) / "corpus"
        self.assets = Path(self.s.assets_dir)
        self.cache = SemanticCache(store.client, self.s)

    async def setup(self) -> None:
        dims = await run_in_threadpool(lambda: (self.enc.dense_dim, self.enc.image_dim))
        await self.store.ensure_collection(*dims)
        await self.cache.ensure(dims[0])

    # -------------------------------------------------------------- public ---
    async def ingest_file(self, session: AsyncSession, rel_path: str,
                          groups: list[str] | None = None, force: bool = False) -> IngestStats:
        t0 = time.perf_counter()
        path = self.root / rel_path
        stats = IngestStats(source=rel_path)
        existing = (await session.execute(
            select(Document).where(Document.source == rel_path))).scalar_one_or_none()
        groups = groups or groups_for(rel_path, load_acl_rules(self.root))

        h = await run_in_threadpool(file_hash, path)
        if (existing and not force and existing.content_hash == h
                and sorted(existing.allowed_groups) == sorted(groups)
                and self._assets_present(existing)):
            stats.status = "unchanged"
            return stats

        doc = await run_in_threadpool(load_document, path, self.root, self.assets)
        doc.allowed_groups = groups
        if doc.images and self.s.ocr_images:
            await run_in_threadpool(self._ocr, doc)
        if self.s.pii_redaction:
            self._redact(doc, stats)
        await self._caption_images(doc, stats)

        chunks = chunk_document(doc, self.s.chunk_tokens, self.s.chunk_overlap_tokens)
        if self.s.contextual_enrichment:
            await self._enrich(doc, chunks, stats)
        img_chunks = image_chunks(doc, start_ordinal=len(chunks))
        all_chunks = chunks + img_chunks

        dense, sparse, img_vecs = await run_in_threadpool(self._embed, all_chunks)
        await self.store.delete_document(doc.doc_id)
        await self.cache.invalidate_doc(doc.doc_id)
        if all_chunks:
            await self.store.upsert_chunks(all_chunks, dense, sparse, img_vecs)

        row = existing or Document(id=doc.doc_id, source=rel_path)
        row.title, row.mime, row.content_hash = doc.title, doc.mime, h
        row.allowed_groups, row.status = groups, "indexed"
        row.chunk_count, row.image_count = len(chunks), len(img_chunks)
        session.add(row)
        await session.commit()

        stats.chunks, stats.images = len(chunks), len(img_chunks)
        stats.seconds = round(time.perf_counter() - t0, 2)
        log.info("ingested", extra={"extra": stats.__dict__})
        return stats

    async def delete_file(self, session: AsyncSession, rel_path: str) -> IngestStats:
        row = (await session.execute(
            select(Document).where(Document.source == rel_path))).scalar_one_or_none()
        if row:
            await self.store.delete_document(row.id)
            await self.cache.invalidate_doc(row.id)
            await session.delete(row)
            await session.commit()
        return IngestStats(source=rel_path, status="deleted")

    async def plan_sync(self, session: AsyncSession) -> tuple[list[str], list[str]]:
        """Diff the corpus folder against the registry -> (to_upsert, to_delete)."""
        on_disk = {
            p.relative_to(self.root).as_posix(): p
            for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
            # images in img/ folders are attachments of a page, indexed with that page
            and not (p.suffix.lower() in IMAGE_EXTS and "img" in p.relative_to(self.root).parts)
        }
        rules = load_acl_rules(self.root)
        known = {d.source: d for d in (await session.execute(select(Document))).scalars()}
        to_upsert = []
        for rel, p in sorted(on_disk.items()):
            d = known.get(rel)
            if (d is None or d.content_hash != await run_in_threadpool(file_hash, p)
                    or sorted(d.allowed_groups) != sorted(groups_for(rel, rules))
                    or not self._assets_present(d)):
                to_upsert.append(rel)
        to_delete = sorted(set(known) - set(on_disk))
        return to_upsert, to_delete

    # ------------------------------------------------------------- helpers ---
    def _assets_present(self, d: Document) -> bool:
        """An index restored without its extracted images (e.g. a new data volume next to
        an old vector index) is stale even if the source file is unchanged."""
        return not d.image_count or (self.assets / d.id).is_dir()

    def _ocr(self, doc: ParsedDocument) -> None:
        for img in doc.images:
            img.ocr_text = ocr_image(self.assets / img.asset_path)

    @staticmethod
    def _redact(doc: ParsedDocument, stats: IngestStats) -> None:
        def add(counts: dict[str, int]) -> None:
            for k, v in counts.items():
                stats.pii_redactions[k] = stats.pii_redactions.get(k, 0) + v

        for sec in doc.sections:
            sec.text, counts = redact_pii(sec.text)
            add(counts)
        for img in doc.images:  # screenshots leak secrets too
            img.ocr_text, counts = redact_pii(img.ocr_text)
            add(counts)

    async def _caption_images(self, doc: ParsedDocument, stats: IngestStats) -> None:
        """VLM captions make images searchable by meaning and by the text inside them.
        Without an LLM we fall back to document context + CLIP (still searchable)."""
        if not (doc.images and self.s.caption_images and self.llm.available
                and self.s.llm_vision):
            return

        async def caption(img) -> None:
            try:
                res = await self.llm.complete(
                    [{"role": "user", "content": [
                        {"type": "text",
                         "text": prompts.CAPTION_PROMPT.format(
                             context=f"{img.context[:400]}\nOCR text: {img.ocr_text[:400]}")},
                        image_part(self.assets / img.asset_path),
                    ]}],
                    fast=True, max_tokens=250,
                )
                img.caption = res.text.strip()
                stats.llm_calls += 1
            except (LLMUnavailable, Exception) as e:  # never fail ingestion on a caption
                log.warning("caption failed", extra={"extra": {"img": img.asset_path,
                                                               "err": str(e)[:200]}})

        await asyncio.gather(*(caption(i) for i in doc.images))

    async def _enrich(self, doc: ParsedDocument, chunks: list[Chunk],
                      stats: IngestStats) -> None:
        """Contextual retrieval: prepend an LLM-written situating sentence to each chunk."""
        if not self.llm.available:
            return
        excerpt = "\n".join(s.text for s in doc.sections)[:6000]

        async def enrich(c: Chunk) -> None:
            try:
                res = await self.llm.complete([{"role": "user", "content":
                    prompts.CONTEXT_PROMPT.format(title=doc.title, doc_excerpt=excerpt,
                                                  chunk=c.text)}], fast=True, max_tokens=120)
                c.embed_text = f"{res.text.strip()}\n\n{c.embed_text}"
                stats.llm_calls += 1
            except Exception as e:
                log.warning("enrich failed", extra={"extra": {"err": str(e)[:200]}})

        await asyncio.gather(*(enrich(c) for c in chunks))

    def _embed(self, chunks: list[Chunk]):
        texts = [c.embed_text for c in chunks]
        dense = self.enc.embed_dense(texts) if texts else []
        sparse = self.enc.embed_sparse(texts) if texts else []
        img = [c for c in chunks if c.modality == Modality.IMAGE and c.image_path]
        img_vecs = {}
        if img:
            vecs = self.enc.embed_images([self.assets / c.image_path for c in img])
            img_vecs = {c.chunk_id: v for c, v in zip(img, vecs, strict=True)}
        return dense, sparse, img_vecs

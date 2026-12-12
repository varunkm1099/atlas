"""Structure-aware chunking.

Strategy (each step is an eval-backed decision; see docs/adr/0004-chunking.md):
1. Never cross a section boundary: a chunk belongs to exactly one heading path.
2. Tables are atomic: splitting a table destroys its meaning.
3. Long sections are split on paragraph -> sentence boundaries, packed up to
   ``max_tokens`` with ``overlap`` tokens carried over.
4. Each chunk's *embedded* text is prefixed with a breadcrumb
   ("Title > Section > Subsection") so short chunks keep their context.
5. Tiny sections are merged into the previous chunk (heading kept inline) to avoid
   low-information chunks that pollute the top-k.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from atlas.schemas import Chunk, Modality, ParsedDocument, Section

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD = re.compile(r"\S+")


def approx_tokens(text: str) -> int:
    """~1.3 tokens per word for English; avoids loading a tokenizer per chunk."""
    return int(len(_WORD.findall(text)) * 1.3) + 1


def _split_units(text: str) -> list[str]:
    """Paragraphs, falling back to sentences for very long paragraphs."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        units.extend(_SENT.split(para) if approx_tokens(para) > 200 else [para])
    return units


def _pack(units: list[str], max_tokens: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for u in units:
        t = approx_tokens(u)
        if cur and cur_tok + t > max_tokens:
            chunks.append("\n\n".join(cur))
            # carry trailing units as overlap
            carry: list[str] = []
            carry_tok = 0
            for prev in reversed(cur):
                pt = approx_tokens(prev)
                if carry_tok + pt > overlap:
                    break
                carry.insert(0, prev)
                carry_tok += pt
            cur, cur_tok = carry, carry_tok
        cur.append(u)
        cur_tok += t
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def breadcrumb(title: str, heading_path: list[str]) -> str:
    parts = [title] + [h for h in heading_path if h and h != title]
    return " > ".join(parts)


def chunk_id(doc_id: str, ordinal: int, text: str) -> str:
    # Deterministic UUID-shaped id: same content -> same id (idempotent upserts).
    h = hashlib.sha1(f"{doc_id}:{ordinal}:{text}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def chunk_document(doc: ParsedDocument, max_tokens: int = 350, overlap: int = 50,
                   min_tokens: int = 40) -> list[Chunk]:
    pieces: list[tuple[Section, str]] = []
    for sec in doc.sections:
        sec.text = unicodedata.normalize("NFKC", sec.text)  # PDF ligatures etc.
        if sec.modality == Modality.TABLE:
            pieces.append((sec, sec.text))
            continue
        for text in _pack(_split_units(sec.text), max_tokens, overlap):
            pieces.append((sec, text))

    merged: list[tuple[Section, str]] = []
    for sec, text in pieces:
        if (
            merged
            and sec.modality == Modality.TEXT
            and merged[-1][0].modality == Modality.TEXT
            and approx_tokens(text) < min_tokens
            and approx_tokens(merged[-1][1]) + approx_tokens(text) <= max_tokens
        ):
            prev_sec, prev_text = merged[-1]
            if sec.heading_path != prev_sec.heading_path and sec.heading_path:
                text = f"{sec.heading_path[-1]}:\n{text}"  # keep the merged heading inline
            merged[-1] = (prev_sec, prev_text + "\n\n" + text)
        else:
            merged.append((sec, text))

    chunks: list[Chunk] = []
    for i, (sec, text) in enumerate(merged):
        crumb = breadcrumb(doc.title, sec.heading_path)
        chunks.append(
            Chunk(
                chunk_id=chunk_id(doc.doc_id, i, text),
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                text=text,
                embed_text=f"{crumb}\n\n{text}",
                modality=sec.modality,
                heading_path=sec.heading_path,
                page=sec.page,
                allowed_groups=doc.allowed_groups,
                ordinal=i,
            )
        )
    return chunks


def image_chunks(doc: ParsedDocument, start_ordinal: int) -> list[Chunk]:
    """One chunk per image. Its text = caption + context, so it is also findable via BM25
    and dense text search, not only through CLIP."""
    out: list[Chunk] = []
    for j, img in enumerate(doc.images):
        desc = img.caption or f"Image from {doc.title}"
        text = f"[Image] {desc}"
        if img.ocr_text:
            text += f"\nText in image: {img.ocr_text[:600]}"
        if img.context:
            ctx = unicodedata.normalize("NFKC", img.context[:400])
            text += f"\nContext: {ctx}"
        ordinal = start_ordinal + j
        out.append(
            Chunk(
                chunk_id=chunk_id(doc.doc_id, ordinal, img.asset_path),
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                text=text,
                embed_text=f"{doc.title}\n\n{text}",
                modality=Modality.IMAGE,
                heading_path=[doc.title],
                page=img.page,
                image_path=img.asset_path,
                allowed_groups=doc.allowed_groups,
                ordinal=ordinal,
            )
        )
    return out

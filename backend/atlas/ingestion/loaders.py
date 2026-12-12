"""Document loaders: Markdown, HTML, PDF (text + tables + images), DOCX, TXT, images.

Every loader produces a structure-preserving ``ParsedDocument`` (heading paths, pages,
tables as Markdown, extracted images) instead of a flat string. Structure is what
makes good chunking possible.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from atlas.schemas import Modality, ParsedDocument, ParsedImage, Section

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
TEXT_EXTS = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf", ".docx"}
SUPPORTED_EXTS = IMAGE_EXTS | TEXT_EXTS
MIN_IMAGE_SIDE = 80  # skip icons / bullets / logos


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doc_id_for(source: str) -> str:
    return hashlib.sha1(source.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- Markdown ---
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _sections_from_markdown(text: str) -> tuple[str | None, list[Section], list[tuple[str, str]]]:
    """Split markdown by headings, tracking the full heading path (breadcrumb)."""
    title: str | None = None
    path: list[str] = []
    buf: list[str] = []
    sections: list[Section] = []
    images: list[tuple[str, str]] = []  # (alt, src)
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(heading_path=list(path), text=body))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and title is None:
                title = heading
            path[:] = path[: level - 1] + [heading]
            continue
        for alt, src in _MD_IMAGE.findall(line):
            images.append((alt, src))
        buf.append(line)
    flush()
    return title, sections, images


def load_markdown(path: Path, rel: str, assets_dir: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    title, sections, md_images = _sections_from_markdown(text)
    images: list[ParsedImage] = []
    for alt, src in md_images:
        img_path = (path.parent / src).resolve()
        if img_path.exists() and img_path.suffix.lower() in IMAGE_EXTS:
            images.append(
                ParsedImage(
                    asset_path=_copy_asset(img_path, assets_dir, doc_id_for(rel)),
                    context=f"{title or path.stem}: {alt}",
                )
            )
    return ParsedDocument(
        doc_id=doc_id_for(rel),
        source=rel,
        title=title or path.stem.replace("-", " ").replace("_", " ").title(),
        mime="text/markdown",
        sections=sections,
        images=images,
    )


# -------------------------------------------------------------------- HTML ---
def load_html(path: Path, rel: str) -> ParsedDocument:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    title = (soup.title.string if soup.title else None) or path.stem
    sections: list[Section] = []
    hpath: list[str] = []
    buf: list[str] = []
    body = soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"]):
        if el.name in {"h1", "h2", "h3", "h4"}:
            if buf:
                sections.append(Section(heading_path=list(hpath), text="\n".join(buf)))
                buf = []
            lvl = int(el.name[1])
            hpath = hpath[: lvl - 1] + [el.get_text(" ", strip=True)]
        else:
            t = el.get_text(" ", strip=True)
            if t:
                buf.append(("- " if el.name == "li" else "") + t)
    if buf:
        sections.append(Section(heading_path=list(hpath), text="\n".join(buf)))
    return ParsedDocument(
        doc_id=doc_id_for(rel), source=rel, title=title.strip(), mime="text/html",
        sections=sections,
    )


# --------------------------------------------------------------------- PDF ---
def _table_to_markdown(rows: list[list[str | None]]) -> str:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r]
    if not rows:
        return ""
    header, *body = rows
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def load_pdf(path: Path, rel: str, assets_dir: Path) -> ParsedDocument:
    import pymupdf

    doc = pymupdf.open(path)
    did = doc_id_for(rel)
    title = (doc.metadata or {}).get("title") or path.stem.replace("_", " ").replace("-", " ")
    sections: list[Section] = []
    images: list[ParsedImage] = []
    seen_xrefs: set[int] = set()

    for pno, page in enumerate(doc, start=1):
        # Tables first, so we can keep them intact as a single Markdown chunk.
        table_rects = []
        try:
            for t in page.find_tables().tables:
                md = _table_to_markdown(t.extract())
                if md:
                    sections.append(
                        Section(heading_path=[title, f"Table (page {pno})"], text=md,
                                page=pno, modality=Modality.TABLE)
                    )
                    table_rects.append(pymupdf.Rect(t.bbox))
        except Exception:  # table detection is best-effort
            pass

        # Text blocks outside tables; detect headings by font size.
        page_dict = page.get_text("dict")
        body_sizes = [
            s["size"] for b in page_dict["blocks"] if b.get("type") == 0
            for ln in b["lines"] for s in ln["spans"] if s["text"].strip()
        ]
        median = sorted(body_sizes)[len(body_sizes) // 2] if body_sizes else 10
        heading = None
        buf: list[str] = []
        for b in page_dict["blocks"]:
            if b.get("type") != 0:
                continue
            if any(pymupdf.Rect(b["bbox"]).intersects(r) for r in table_rects):
                continue
            text = " ".join(s["text"] for ln in b["lines"] for s in ln["spans"]).strip()
            if not text:
                continue
            size = max(s["size"] for ln in b["lines"] for s in ln["spans"])
            if size >= median * 1.25 and len(text) < 120:
                if buf:
                    sections.append(Section(heading_path=[title] + ([heading] if heading else []),
                                            text="\n".join(buf), page=pno))
                    buf = []
                heading = text
            else:
                buf.append(text)
        if buf:
            sections.append(Section(heading_path=[title] + ([heading] if heading else []),
                                    text="\n".join(buf), page=pno))

        # Embedded images (deduplicated by xref, tiny ones skipped).
        page_text = page.get_text()[:600]
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            pix = pymupdf.Pixmap(doc, xref)
            if pix.width < MIN_IMAGE_SIDE or pix.height < MIN_IMAGE_SIDE:
                continue
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            out = assets_dir / did / f"p{pno}_x{xref}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            pix.save(out)
            images.append(ParsedImage(asset_path=f"{did}/{out.name}", page=pno,
                                      context=f"{title}, page {pno}: {page_text}"))
    return ParsedDocument(doc_id=did, source=rel, title=title, mime="application/pdf",
                          sections=sections, images=images)


# -------------------------------------------------------------------- DOCX ---
def load_docx(path: Path, rel: str) -> ParsedDocument:
    import docx

    d = docx.Document(str(path))
    sections: list[Section] = []
    hpath: list[str] = []
    buf: list[str] = []
    for p in d.paragraphs:
        style = (p.style.name or "").lower() if p.style else ""
        if style.startswith("heading") and p.text.strip():
            if buf:
                sections.append(Section(heading_path=list(hpath), text="\n".join(buf)))
                buf = []
            lvl = int(style.split()[-1]) if style.split()[-1].isdigit() else 1
            hpath = hpath[: lvl - 1] + [p.text.strip()]
        elif p.text.strip():
            buf.append(p.text.strip())
    if buf:
        sections.append(Section(heading_path=list(hpath), text="\n".join(buf)))
    for t in d.tables:
        md = _table_to_markdown([[c.text for c in r.cells] for r in t.rows])
        if md:
            sections.append(Section(heading_path=list(hpath), text=md, modality=Modality.TABLE))
    title = hpath[0] if hpath else path.stem
    return ParsedDocument(doc_id=doc_id_for(rel), source=rel, title=title,
                          mime="application/vnd.openxmlformats-officedocument."
                          "wordprocessingml.document", sections=sections)


# ------------------------------------------------------------------- image ---
def _copy_asset(src: Path, assets_dir: Path, did: str) -> str:
    out = assets_dir / did / src.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.stat().st_size != src.stat().st_size:
        out.write_bytes(src.read_bytes())
    return f"{did}/{src.name}"


def load_image(path: Path, rel: str, assets_dir: Path) -> ParsedDocument:
    did = doc_id_for(rel)
    title = path.stem.replace("-", " ").replace("_", " ").title()
    return ParsedDocument(
        doc_id=did, source=rel, title=title, mime=f"image/{path.suffix.lstrip('.').lower()}",
        sections=[],
        images=[ParsedImage(asset_path=_copy_asset(path, assets_dir, did), context=title)],
    )


# ------------------------------------------------------------------ router ---
def load_document(path: Path, root: Path, assets_dir: Path) -> ParsedDocument:
    rel = path.relative_to(root).as_posix()
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        doc = load_markdown(path, rel, assets_dir)
    elif ext in {".html", ".htm"}:
        doc = load_html(path, rel)
    elif ext == ".pdf":
        doc = load_pdf(path, rel, assets_dir)
    elif ext == ".docx":
        doc = load_docx(path, rel)
    elif ext == ".txt":
        doc = ParsedDocument(doc_id=doc_id_for(rel), source=rel, title=path.stem,
                             mime="text/plain",
                             sections=[Section(text=path.read_text(errors="ignore"))])
    elif ext in IMAGE_EXTS:
        doc = load_image(path, rel, assets_dir)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    doc.content_hash = file_hash(path)
    return doc

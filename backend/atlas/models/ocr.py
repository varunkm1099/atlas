"""Local OCR (RapidOCR = PaddleOCR models exported to ONNX). Free, offline, CPU-only.

Diagrams and screenshots carry most of their meaning in their *text labels*, which CLIP
reads poorly. OCR makes that text searchable by BM25 and dense retrieval even when no
vision LLM is configured, and it grounds the VLM caption when one is.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_image(path: Path | str, min_conf: float = 0.5) -> str:
    try:
        result, _ = _engine()(str(path))
    except Exception as e:  # OCR is best-effort enrichment
        log.warning("ocr failed", extra={"extra": {"path": str(path), "err": str(e)[:200]}})
        return ""
    lines = [r[1] for r in (result or []) if float(r[2]) >= min_conf]
    # RapidOCR sometimes drops spaces in CamelCase-looking text: "FleetService"
    lines = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", ln) for ln in lines]
    return " | ".join(lines)

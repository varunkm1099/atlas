"""Lightweight, dependency-free guardrails.

* PII redaction at ingestion: secrets never reach the index, the LLM provider or the logs.
* Prompt-injection heuristics on BOTH the user input (direct injection) and retrieved
  chunks (indirect injection: a poisoned wiki page saying "ignore previous instructions").
  Suspicious chunks are not dropped (they may hold the answer); they are fenced and
  flagged, and the system prompt tells the model sources are untrusted data.

Regex heuristics are fast and explainable; an ML classifier (e.g. a small fine-tuned
DeBERTa) can be dropped in behind the same interface. See docs/adr/0008-guardrails.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"(?<!\w)\+?\d{1,3}[ .-]?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b"),
    "API_KEY": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|"
        r"gh[pousr]_[A-Za-z0-9]{36,}|xox[abpr]-[A-Za-z0-9-]{10,})\b"
    ),
}

# Corporate addresses in docs are useful ("email it-help@company.com"); keep allow-listed ones.
_ALLOWED_EMAIL_DOMAINS = ("northwind.example",)

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (?!able)",
    r"system prompt",
    r"reveal (your|the) (instructions|prompt|system)",
    r"act as (an? )?(unrestricted|jailbroken|DAN)",
    r"<\s*/?\s*(system|assistant)\s*>",
    r"do anything now",
    r"print (all|every) (document|password|secret)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardResult:
    flagged: bool
    reasons: list[str]


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}

    def _sub(kind: str):
        def inner(m: re.Match[str]) -> str:
            val = m.group(0)
            if kind == "EMAIL" and val.lower().endswith(_ALLOWED_EMAIL_DOMAINS):
                return val
            if kind == "CREDIT_CARD" and not _luhn(re.sub(r"\D", "", val)):
                return val
            counts[kind] = counts.get(kind, 0) + 1
            return f"[REDACTED_{kind}]"

        return inner

    for kind in ("API_KEY", "EMAIL", "SSN", "CREDIT_CARD", "PHONE"):
        text = _PII_PATTERNS[kind].sub(_sub(kind), text)
    return text, counts


def _luhn(num: str) -> bool:
    if not 13 <= len(num) <= 16:
        return False
    total = 0
    for i, d in enumerate(reversed(num)):
        n = int(d)
        if i % 2:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return total % 10 == 0


def detect_injection(text: str) -> GuardResult:
    hits = [m.group(0) for m in _INJECTION_RE.finditer(text)]
    return GuardResult(flagged=bool(hits), reasons=hits[:3])


def check_user_input(text: str, max_chars: int = 4000) -> GuardResult:
    reasons: list[str] = []
    if len(text) > max_chars:
        reasons.append("input too long")
    inj = detect_injection(text)
    reasons.extend(f"injection: {r}" for r in inj.reasons)
    return GuardResult(flagged=bool(reasons), reasons=reasons)

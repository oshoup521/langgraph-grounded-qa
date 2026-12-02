"""Mask personal data before it reaches the model or the logs.

Regexes are a starting point, not a complete PII solution: names and addresses
need a dedicated detector (for example Microsoft Presidio). The principle is the
part that matters: mask on the way in, not on the way out.
"""

from __future__ import annotations

import re
from collections import Counter


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


# Order matters: card numbers before generic phone numbers.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\w])\+?\d[\d ()-]{8,}\d\b")),
]


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Return the text with PII replaced by [LABEL] markers, plus counts per label."""
    found: Counter[str] = Counter()

    def replace(label: str):
        def _sub(m: re.Match[str]) -> str:
            raw = m.group(0)
            if label == "CARD" and not _luhn_ok(re.sub(r"\D", "", raw)):
                return raw  # not a real card number; leave it for the other patterns
            found[label] += 1
            return f"[{label}]"

        return _sub

    for label, pattern in _PATTERNS:
        text = pattern.sub(replace(label), text)
    return text, dict(found)

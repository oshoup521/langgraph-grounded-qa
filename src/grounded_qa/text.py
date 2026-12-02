"""Small text helpers shared by retrieval and guardrails."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does did for from has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to up us was we what when
    where which who why will with would you your much many any some get got also just about there's i'm
    can't don't it's""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _stem(word: str) -> str:
    # Deliberately tiny: enough to match "notes"/"note" and "devices"/"device".
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_terms(text: str) -> list[str]:
    """Lower-cased, lightly stemmed words without stopwords."""
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def numbers(text: str) -> set[str]:
    """Numbers mentioned in the text ("$40" -> "40", "1.3" -> "1.3")."""
    return set(re.findall(r"\d+(?:\.\d+)?", text))


# Split after ".", "!", "?" (or after a citation that follows them), never
# before a "[...]" citation: it belongs to the sentence it closes.
_SENTENCE_END = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z\"'(])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text.strip())]
    return [p for p in parts if p]

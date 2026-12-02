"""Keyword retrieval over a folder of Markdown docs, with a 0-1 relevance score.

Dependency-free on purpose, so the demo and tests run anywhere. The interface is
what matters: swap in a vector store (Pinecone, Chroma, pgvector...) by returning
the same `Chunk` objects with a comparable score.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .text import content_terms


@dataclass(frozen=True)
class Chunk:
    id: str
    """Citation id, e.g. "plans-and-billing#2"."""
    source: str
    text: str
    score: float = 0.0
    terms: tuple[str, ...] = field(default=(), repr=False, compare=False)


def load_chunks(docs_dir: Path) -> list[Chunk]:
    """One chunk per paragraph, so citations point at a specific passage."""
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        paragraphs = [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
        for i, para in enumerate(paragraphs):
            if para.startswith("#"):
                continue  # titles alone are poor evidence
            text = " ".join(line.strip() for line in para.splitlines())
            chunks.append(Chunk(id=f"{path.stem}#{i}", source=path.name, text=text, terms=tuple(content_terms(text))))
    if not chunks:
        raise ValueError(f"No Markdown documents found in {docs_dir}")
    return chunks


class KeywordRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        df: Counter[str] = Counter()
        for c in chunks:
            df.update(set(c.terms))
        n = len(chunks)
        self.idf = {t: math.log(1 + n / f) for t, f in df.items()}
        # Words the corpus has never seen weigh as much as the rarest known word,
        # so off-topic questions score low instead of matching on filler words.
        self.unseen_idf = max(self.idf.values()) if self.idf else 1.0

    @classmethod
    def from_dir(cls, docs_dir: Path) -> KeywordRetriever:
        return cls(load_chunks(docs_dir))

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        q_terms = set(content_terms(query))
        if not q_terms:
            return []
        weights = {t: self.idf.get(t, self.unseen_idf) for t in q_terms}
        total = sum(weights.values())
        scored = []
        for c in self.chunks:
            present = set(c.terms)
            coverage = sum(w for t, w in weights.items() if t in present) / total
            if coverage > 0:
                tf = sum(c.terms.count(t) for t in q_terms)
                scored.append((coverage, tf, c))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [
            Chunk(id=c.id, source=c.source, text=c.text, score=round(cov, 3), terms=c.terms)
            for cov, _tf, c in scored[:top_k]
        ]

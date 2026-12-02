"""Guardrail checks that run inside the graph, after every generation.

The point is to catch a bad answer at the step that produced it, so the graph
can retry with feedback or flag the run, instead of filtering only the final
output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retriever import Chunk
from .text import content_terms, numbers, split_sentences

REFUSAL = "I don't know based on the provided documents."
_CITATION = re.compile(r"\[([\w-]+#\d+)\]")


@dataclass
class GroundingReport:
    faithfulness: float
    """Share of sentences supported by the retrieved context (0-1)."""
    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)
    refused: bool = False

    def passed(self, min_faithfulness: float) -> bool:
        return self.refused or (
            self.faithfulness >= min_faithfulness and not self.unknown_citations and not self.uncited_sentences
        )

    def feedback(self) -> str:
        """Instructions for the retry prompt."""
        notes = []
        if self.unsupported:
            notes.append("These sentences are not supported by the context; remove or fix them: "
                         + " | ".join(self.unsupported))
        if self.unknown_citations:
            notes.append("These citations do not exist; cite only the ids shown: " + ", ".join(self.unknown_citations))
        if self.uncited_sentences:
            notes.append("Every sentence needs a citation: " + " | ".join(self.uncited_sentences))
        return "\n".join(notes)


def _is_refusal(answer: str) -> bool:
    return "i don't know" in answer.lower() or "i do not know" in answer.lower()


def _sentence_supported(sentence: str, chunks: list[Chunk], min_overlap: float) -> bool:
    claim = re.sub(_CITATION, "", sentence)
    terms = set(content_terms(claim))
    if not terms:
        return True
    context_numbers = set().union(*(numbers(c.text) for c in chunks)) if chunks else set()
    # A number the context never mentions (a price, a limit, a date) is the most
    # common hallucination in docs Q&A, so it fails the sentence outright.
    if numbers(claim) - context_numbers:
        return False
    best = max((len(terms & set(c.terms)) / len(terms) for c in chunks), default=0.0)
    return best >= min_overlap


def check_answer(answer: str, chunks: list[Chunk], min_overlap: float = 0.6) -> GroundingReport:
    if _is_refusal(answer):
        return GroundingReport(faithfulness=1.0, refused=True)

    sentences = split_sentences(answer)
    if not sentences:
        return GroundingReport(faithfulness=0.0, unsupported=[answer])

    known = {c.id for c in chunks}
    report = GroundingReport(faithfulness=0.0)
    for s in sentences:
        cited = _CITATION.findall(s)
        report.unknown_citations += [c for c in cited if c not in known]
        if not cited:
            report.uncited_sentences.append(s)
        (report.supported if _sentence_supported(s, chunks, min_overlap) else report.unsupported).append(s)
    report.faithfulness = round(len(report.supported) / len(sentences), 3)
    return report

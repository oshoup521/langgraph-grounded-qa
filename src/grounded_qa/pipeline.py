"""Run the graph, score the run and log it."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .config import Settings
from .evaluate import log_run, score_run
from .graph import Status, build_graph
from .llm import LLM, LiteLLMClient
from .retriever import Chunk, KeywordRetriever
from .tokens import TokenAudit


@dataclass
class QAResult:
    question: str
    answer: str
    status: Status
    sources: list[Chunk]
    scores: dict
    attempts: int
    pii_found: dict[str, int]
    audit: TokenAudit = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "status": self.status,
            "sources": [{"id": c.id, "score": c.score} for c in self.sources],
            "scores": self.scores,
            "attempts": self.attempts,
            "pii_found": self.pii_found,
            "tokens": {"total": self.audit.total_tokens, "calls": self.audit.as_dicts()},
        }


@lru_cache(maxsize=4)
def _retriever(docs_dir: Path) -> KeywordRetriever:
    return KeywordRetriever.from_dir(docs_dir)


def answer_question(
    question: str,
    settings: Settings | None = None,
    llm: LLM | None = None,
    retriever: KeywordRetriever | None = None,
) -> QAResult:
    settings = settings or Settings.from_env()
    llm = llm or LiteLLMClient(settings.model, settings.temperature)
    retriever = retriever or _retriever(Path(settings.docs_dir))

    audit = TokenAudit()
    graph = build_graph(settings, llm, retriever)
    state = graph.invoke({"question": question, "attempts": 0, "audit": audit})

    chunks = state.get("chunks", [])
    scores = score_run(state["masked_question"], state["answer"], chunks, state["report"])
    result = QAResult(
        question=state["masked_question"],  # never keep the unmasked question
        answer=state["answer"],
        status=state["status"],
        sources=chunks if state["status"] != "refused" else [],
        scores=scores,
        attempts=state.get("attempts", 0),
        pii_found=state.get("pii_found", {}),
        audit=audit,
    )
    log_run(settings.runs_log, {"model": llm.name, **result.to_dict()})
    return result

"""Score every run, not a sample.

Built-in scores need no API key. Set GQA_DEEPEVAL=1 (and install the `eval`
extra) to add DeepEval's LLM-judged faithfulness alongside them.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .guardrails import GroundingReport
from .retriever import Chunk


def score_run(question: str, answer: str, chunks: list[Chunk], report: GroundingReport) -> dict:
    scores: dict[str, float | bool | None] = {
        "faithfulness": report.faithfulness,
        "context_relevance": round(sum(c.score for c in chunks) / len(chunks), 3) if chunks else 0.0,
        "all_sentences_cited": not report.uncited_sentences,
        "refused": report.refused,
    }
    if os.environ.get("GQA_DEEPEVAL") == "1" and chunks and not report.refused:
        scores["deepeval_faithfulness"] = _deepeval_faithfulness(question, answer, chunks)
    return scores


def _deepeval_faithfulness(question: str, answer: str, chunks: list[Chunk]) -> float | None:
    try:
        from deepeval.metrics import FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
    except ImportError:
        return None
    case = LLMTestCase(input=question, actual_output=answer, retrieval_context=[c.text for c in chunks])
    metric = FaithfulnessMetric(threshold=0.8)
    metric.measure(case)
    return round(float(metric.score), 3)


def log_run(path: Path | None, record: dict) -> None:
    """Append one JSON line per run, so quality can be charted over time."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")

"""Grounded docs Q&A in LangGraph: RAG grounding, guardrail nodes, PII masking,
evaluation on every run and per-node token audits."""

from .config import Settings
from .pipeline import QAResult, answer_question

__all__ = ["QAResult", "Settings", "answer_question"]
__version__ = "0.1.0"

"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "data" / "docs"


@dataclass(frozen=True)
class Settings:
    model: str = "openai/gpt-4o-mini"
    """Any LiteLLM model string, e.g. anthropic/claude-sonnet-4-5 or ollama/llama3.1."""
    docs_dir: Path = DEFAULT_DOCS
    top_k: int = 3
    min_retrieval_score: float = 0.6
    """Below this, the question is refused before any LLM call (saves tokens)."""
    min_faithfulness: float = 0.8
    """Share of answer sentences that must be supported by the retrieved context."""
    max_retries: int = 2
    temperature: float = 0.0
    runs_log: Path | None = Path("runs/runs.jsonl")
    """Every run is scored and appended here. Set GQA_RUNS_LOG= (empty) to disable."""

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        log = env("GQA_RUNS_LOG")
        return cls(
            model=env("GQA_MODEL", cls.model),
            docs_dir=Path(env("GQA_DOCS_DIR", str(DEFAULT_DOCS))),
            top_k=int(env("GQA_TOP_K", cls.top_k)),
            min_retrieval_score=float(env("GQA_MIN_RETRIEVAL_SCORE", cls.min_retrieval_score)),
            min_faithfulness=float(env("GQA_MIN_FAITHFULNESS", cls.min_faithfulness)),
            max_retries=int(env("GQA_MAX_RETRIES", cls.max_retries)),
            runs_log=cls.runs_log if log is None else (Path(log) if log else None),
        )

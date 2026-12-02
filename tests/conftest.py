from pathlib import Path

import pytest

from grounded_qa.config import Settings
from grounded_qa.retriever import KeywordRetriever

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture(scope="session")
def retriever() -> KeywordRetriever:
    return KeywordRetriever.from_dir(DOCS)


@pytest.fixture
def settings() -> Settings:
    return Settings(docs_dir=DOCS, runs_log=None)

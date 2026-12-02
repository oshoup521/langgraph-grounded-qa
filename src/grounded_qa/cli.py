"""Command line: grounded-qa "How much is the Plus plan per year?" """

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .llm import FakeLLM, LiteLLMClient
from .pipeline import answer_question

_STATUS = {"answered": "ANSWERED", "refused": "REFUSED (not in the docs)", "flagged": "FLAGGED for human review"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="grounded-qa", description="Ask a question about the docs in data/docs.")
    p.add_argument("question")
    p.add_argument("--model", help="LiteLLM model string (default: $GQA_MODEL or openai/gpt-4o-mini)")
    p.add_argument("--docs", type=Path, help="Folder of Markdown docs (default: data/docs)")
    p.add_argument("--demo", action="store_true", help="Use the built-in fake model: no API key needed")
    p.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = p.parse_args(argv)

    settings = Settings.from_env()
    if args.model:
        settings = replace(settings, model=args.model)
    if args.docs:
        settings = replace(settings, docs_dir=args.docs)
    llm = FakeLLM() if args.demo else LiteLLMClient(settings.model, settings.temperature)

    result = answer_question(args.question, settings=settings, llm=llm)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(f"\n{result.answer}\n")
    print(f"Status:   {_STATUS[result.status]} after {result.attempts} generation(s)")
    if result.sources:
        print("Sources:  " + ", ".join(f"{c.id} ({c.score:.2f})" for c in result.sources))
    if result.pii_found:
        print("PII masked before the model saw it: " + ", ".join(f"{k} x{v}" for k, v in result.pii_found.items()))
    print("Scores:   " + ", ".join(f"{k}={v}" for k, v in result.scores.items()))
    print("\nToken audit\n" + result.audit.table())
    return 0


if __name__ == "__main__":
    sys.exit(main())

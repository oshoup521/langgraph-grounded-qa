"""LLM clients: any provider through LiteLLM, plus a fake model for tests and demos."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

Message = dict[str, str]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLM(Protocol):
    name: str

    def complete(self, messages: list[Message]) -> LLMResponse: ...


class LiteLLMClient:
    """OpenAI, Anthropic, Gemini, Ollama, Bedrock... chosen by the model string."""

    def __init__(self, model: str, temperature: float = 0.0):
        self.name = model
        self.temperature = temperature

    def complete(self, messages: list[Message]) -> LLMResponse:
        import litellm  # imported lazily so tests never need it

        resp = litellm.completion(model=self.name, messages=messages, temperature=self.temperature)
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class FakeLLM:
    """Deterministic stand-in for a real model.

    By default it answers extractively: it copies the first sentences of the
    best context chunk and cites it, which is enough to exercise the whole graph
    without an API key. Pass `responses` to script exact replies in tests.
    """

    name = "fake/extractive"

    def __init__(self, responses: list[str] | Callable[[list[Message]], str] | None = None):
        self._responses = responses
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message]) -> LLMResponse:
        self.calls.append(messages)
        if callable(self._responses):
            text = self._responses(messages)
        elif self._responses:
            text = self._responses[min(len(self.calls), len(self._responses)) - 1]
        else:
            text = self._extractive(messages)
        prompt = " ".join(m["content"] for m in messages)
        return LLMResponse(text=text, prompt_tokens=_approx_tokens(prompt), completion_tokens=_approx_tokens(text))

    @staticmethod
    def _extractive(messages: list[Message]) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[([\w-]+#\d+)\]\s*(.+)", user)
        if not m:
            return "I don't know based on the provided documents."
        cid, text = m.group(1), m.group(2)
        first = re.split(r"(?<=[.!?])\s+", text.strip())[:2]
        return " ".join(f"{s} [{cid}]" for s in first)

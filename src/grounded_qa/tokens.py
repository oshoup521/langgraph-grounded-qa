"""Per-node token and latency audit: the waste you can see is the waste you can cut."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TokenEntry:
    node: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


@dataclass
class TokenAudit:
    entries: list[TokenEntry] = field(default_factory=list)

    def record(self, node: str, prompt_tokens: int, completion_tokens: int, latency_ms: int) -> None:
        self.entries.append(TokenEntry(node, prompt_tokens, completion_tokens, latency_ms))

    @property
    def total_tokens(self) -> int:
        return sum(e.prompt_tokens + e.completion_tokens for e in self.entries)

    @property
    def llm_calls(self) -> int:
        return len(self.entries)

    def as_dicts(self) -> list[dict]:
        return [asdict(e) for e in self.entries]

    def table(self) -> str:
        if not self.entries:
            return "No LLM calls (answered or refused before generation)."
        rows = [f"{'node':<12}{'prompt':>8}{'output':>8}{'ms':>8}"]
        rows += [f"{e.node:<12}{e.prompt_tokens:>8}{e.completion_tokens:>8}{e.latency_ms:>8}" for e in self.entries]
        rows.append(f"{'total':<12}{sum(e.prompt_tokens for e in self.entries):>8}"
                    f"{sum(e.completion_tokens for e in self.entries):>8}"
                    f"{sum(e.latency_ms for e in self.entries):>8}")
        return "\n".join(rows)

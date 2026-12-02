"""The LangGraph pipeline.

    mask_pii -> retrieve --(context too weak)--> refuse
                    |
                generate <---(retry with feedback)---+
                    |                                |
              check_answer --(failed, retries left)--+
                    |                \
                 finalize        flag_for_review   (failed, no retries left)
"""

from __future__ import annotations

import re
import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .guardrails import REFUSAL, GroundingReport, check_answer
from .llm import LLM, Message
from .pii import mask_pii
from .retriever import Chunk, KeywordRetriever
from .tokens import TokenAudit

SYSTEM_PROMPT = f"""You answer questions using ONLY the documentation context you are given.
Rules:
- Use only facts stated in the context. Never add outside knowledge.
- End every sentence with the id of the chunk it came from, like [plans-and-billing#2].
- If the context does not answer the question, reply exactly: "{REFUSAL}"
- Answer in 1-4 short sentences."""

Status = Literal["answered", "refused", "flagged"]


class QAState(TypedDict, total=False):
    question: str
    masked_question: str
    pii_found: dict[str, int]
    chunks: list[Chunk]
    retrieval_score: float
    answer: str
    attempts: int
    feedback: str
    report: GroundingReport
    status: Status
    audit: TokenAudit


def build_messages(question: str, chunks: list[Chunk], feedback: str = "") -> list[Message]:
    context = "\n".join(f"[{c.id}] {c.text}" for c in chunks)
    user = f"Context:\n{context}\n\nQuestion: {question}"
    if feedback:
        user += f"\n\nYour previous answer failed the grounding check.\n{feedback}\nAnswer again."
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_graph(settings: Settings, llm: LLM, retriever: KeywordRetriever):
    def mask_pii_node(state: QAState) -> QAState:
        masked, found = mask_pii(state["question"])
        return {"masked_question": masked, "pii_found": found}

    def retrieve(state: QAState) -> QAState:
        # "[EMAIL]"-style placeholders are not content; keep them out of the search.
        query = re.sub(r"\[[A-Z]+\]", " ", state["masked_question"])
        chunks = retriever.search(query, top_k=settings.top_k)
        return {"chunks": chunks, "retrieval_score": chunks[0].score if chunks else 0.0}

    def route_after_retrieve(state: QAState) -> str:
        # Refusing before the LLM call is the cheapest guardrail there is.
        return "generate" if state["retrieval_score"] >= settings.min_retrieval_score else "refuse"

    def generate(state: QAState) -> QAState:
        messages = build_messages(state["masked_question"], state["chunks"], state.get("feedback", ""))
        start = time.perf_counter()
        resp = llm.complete(messages)
        state["audit"].record("generate", resp.prompt_tokens, resp.completion_tokens,
                              int((time.perf_counter() - start) * 1000))
        return {"answer": resp.text.strip(), "attempts": state.get("attempts", 0) + 1}

    def check(state: QAState) -> QAState:
        report = check_answer(state["answer"], state["chunks"])
        return {"report": report, "feedback": report.feedback()}

    def route_after_check(state: QAState) -> str:
        if state["report"].passed(settings.min_faithfulness):
            return "finalize"
        return "generate" if state["attempts"] <= settings.max_retries else "flag_for_review"

    def refuse(state: QAState) -> QAState:
        return {"answer": REFUSAL, "status": "refused", "report": GroundingReport(faithfulness=1.0, refused=True)}

    def finalize(state: QAState) -> QAState:
        return {"status": "refused" if state["report"].refused else "answered"}

    def flag_for_review(state: QAState) -> QAState:
        # In production this would open a review task; here the run is marked.
        return {"status": "flagged"}

    graph = StateGraph(QAState)
    graph.add_node("mask_pii", mask_pii_node)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("check_answer", check)
    graph.add_node("refuse", refuse)
    graph.add_node("finalize", finalize)
    graph.add_node("flag_for_review", flag_for_review)

    graph.add_edge(START, "mask_pii")
    graph.add_edge("mask_pii", "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve, {"generate": "generate", "refuse": "refuse"})
    graph.add_edge("generate", "check_answer")
    graph.add_conditional_edges(
        "check_answer",
        route_after_check,
        {"finalize": "finalize", "generate": "generate", "flag_for_review": "flag_for_review"},
    )
    for terminal in ("refuse", "finalize", "flag_for_review"):
        graph.add_edge(terminal, END)
    return graph.compile()

# langgraph-grounded-qa

[![CI](https://github.com/oshoup521/langgraph-grounded-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/oshoup521/langgraph-grounded-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A docs Q&A agent in **LangGraph** that answers only from your documents, and checks itself before it answers.

It is a small, readable reference for the four techniques in my post
[How We Cut LLM Hallucination by ~90% Without Changing the Model](https://www.oshoupadhyay.in/blog/how-we-cut-llm-hallucination-by-90-without-changing-the-model):

| Technique | Where it lives |
|---|---|
| **Ground generation in your own data**: retrieve passages, answer only from them, cite every sentence | [`retriever.py`](src/grounded_qa/retriever.py), [`graph.py`](src/grounded_qa/graph.py) |
| **Guardrails inside the graph**: a check node after generation that retries with feedback or flags the run | [`guardrails.py`](src/grounded_qa/guardrails.py) |
| **PII masking on the way in**: emails, phone numbers, cards, PAN and Aadhaar never reach the model | [`pii.py`](src/grounded_qa/pii.py) |
| **Measure every run and audit tokens**: scores and per-node token use for every question, logged as JSON lines | [`evaluate.py`](src/grounded_qa/evaluate.py), [`tokens.py`](src/grounded_qa/tokens.py) |

It works with any model through **LiteLLM** (OpenAI, Anthropic, Gemini, Ollama, Bedrock...), and it ships with a
fake model so you can run the demo and the tests **without an API key**.

## How it works

```mermaid
flowchart TD
    Q([question]) --> M[mask_pii]
    M --> R[retrieve]
    R -- "context too weak<br/>(no LLM call)" --> X[refuse]
    R -- "relevant passages" --> G[generate]
    G --> C{check_answer}
    C -- "grounded + cited" --> F[finalize]
    C -- "failed, retries left<br/>(retry with feedback)" --> G
    C -- "failed, no retries left" --> H[flag_for_review]
    X --> E([result + scores + token audit])
    F --> E
    H --> E
```

- **`retrieve`** scores passages from `data/docs` (0 to 1). If nothing relevant comes back, the question is
  **refused before any LLM call**, the cheapest guardrail there is.
- **`generate`** asks the model to answer only from the passages and to end every sentence with a citation such as
  `[plans-and-billing#2]`.
- **`check_answer`** splits the answer into sentences and fails any sentence that is not supported by the context,
  cites a passage that does not exist, has no citation, or **mentions a number the context never mentions**
  (prices and limits are the most common hallucination in docs Q&A).
- On failure the graph loops back to `generate` with the exact problems as feedback; after `GQA_MAX_RETRIES` it
  flags the run for human review instead of passing a bad answer on.

## Quickstart

```bash
git clone https://github.com/oshoup521/langgraph-grounded-qa
cd langgraph-grounded-qa
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# No API key needed: the built-in extractive fake model
python -m grounded_qa --demo "How long do deleted notes stay in the Trash?"
```

```text
Plus and Team plans keep version history for 90 days; the Free plan keeps 7 days. [export-and-backup#3]
Deleted notes stay in the Trash for 30 days before they are removed permanently. [export-and-backup#3]

Status:   ANSWERED after 1 generation(s)
Sources:  export-and-backup#3 (0.76), plans-and-billing#3 (0.19), getting-started#2 (0.09)
Scores:   faithfulness=1.0, context_relevance=0.344, all_sentences_cited=True, refused=False

Token audit
node          prompt  output      ms
generate         260      51       0
total            260      51       0
```

Off-topic questions are refused without spending a token:

```text
$ python -m grounded_qa --demo "Who won the cricket world cup?"
I don't know based on the provided documents.
Status:   REFUSED (not in the docs) after 0 generation(s)
```

### With a real model

```bash
cp .env.example .env            # set GQA_MODEL and the matching API key, then export them
export OPENAI_API_KEY=sk-...
python -m grounded_qa "How much does the Plus plan cost per year?"
python -m grounded_qa --model anthropic/claude-sonnet-4-5 "Can I get a refund on a monthly plan?"
python -m grounded_qa --model ollama/llama3.1 "How do I turn on two-factor authentication?"
```

Use your own documents with `--docs path/to/markdown/folder` (one chunk per paragraph).

### From Python

```python
from grounded_qa import answer_question

result = answer_question("How do I export a notebook as PDF?")
print(result.status, result.answer)
print(result.scores)          # faithfulness, context_relevance, ...
print(result.audit.table())   # tokens and latency per LLM call
```

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `GQA_MODEL` | `openai/gpt-4o-mini` | Any [LiteLLM model string](https://docs.litellm.ai/docs/providers) |
| `GQA_DOCS_DIR` | `data/docs` | Folder of Markdown documents |
| `GQA_TOP_K` | `3` | Passages passed to the model |
| `GQA_MIN_RETRIEVAL_SCORE` | `0.6` | Below this, refuse before generation |
| `GQA_MIN_FAITHFULNESS` | `0.8` | Share of sentences that must be supported |
| `GQA_MAX_RETRIES` | `2` | Regenerations before a run is flagged |
| `GQA_RUNS_LOG` | `runs/runs.jsonl` | Every run, scored, one JSON line each (empty = off) |
| `GQA_DEEPEVAL` | unset | `1` adds DeepEval's LLM-judged faithfulness (`pip install -e ".[eval]"`) |

## Evaluation on every run

Every call to `answer_question` is scored and appended to `runs/runs.jsonl` with the model, status, sources,
scores and token use, so quality can be charted over time and a drop treated like a failing test.

The built-in scores (`faithfulness`, `context_relevance`, `all_sentences_cited`) need no API key. Set
`GQA_DEEPEVAL=1` to add [DeepEval](https://github.com/confident-ai/deepeval)'s faithfulness metric, which uses an
LLM judge. The same hook is where RAGAS metrics such as context precision and recall slot in.

## Tests

```bash
pytest -q
```

The suite runs every path through the graph with the fake model: a grounded answer, a hallucinated price that is
caught and fixed on retry, a persistent hallucination that gets flagged, an off-topic question refused with zero
LLM calls, and PII that never reaches the model. CI runs it on Python 3.10 and 3.12.

## Project layout

```text
src/grounded_qa/
  graph.py        LangGraph StateGraph: nodes, routing, retry loop
  pipeline.py     answer_question(): run the graph, score, log
  retriever.py    dependency-free keyword retrieval with 0-1 scores
  guardrails.py   grounding, citation and number checks + retry feedback
  pii.py          masking for emails, phones, cards (Luhn), PAN, Aadhaar
  evaluate.py     per-run scores, optional DeepEval, JSONL run log
  tokens.py       per-node token and latency audit
  llm.py          LiteLLM client + deterministic fake model
  cli.py          python -m grounded_qa
data/docs/        sample help-centre docs for a fictional app, "Nimbus Notes"
tests/            pytest suite (no API keys)
```

## Going further

- **Swap the retriever** for embeddings in Pinecone, Chroma or pgvector: return the same `Chunk` objects with a
  comparable score and nothing else changes.
- **Replace the lexical grounding check** with an LLM judge or NLI model for paraphrased answers; keep the number
  check, it is cheap and catches the costliest errors.
- **Route flagged runs** to a review queue instead of returning them.

## License

MIT, see [LICENSE](LICENSE). Written by [Osho Upadhyay](https://www.oshoupadhyay.in).

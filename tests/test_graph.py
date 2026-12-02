from grounded_qa.guardrails import REFUSAL
from grounded_qa.llm import FakeLLM
from grounded_qa.pipeline import answer_question

QUESTION = "How much does the Plus plan cost per year?"


def _cid(retriever):
    return retriever.search(QUESTION)[0].id


def test_grounded_answer_in_one_pass(settings, retriever):
    llm = FakeLLM([f"The Plus plan costs $40 per year. [{_cid(retriever)}]"])
    result = answer_question(QUESTION, settings=settings, llm=llm, retriever=retriever)
    assert result.status == "answered"
    assert result.attempts == 1
    assert result.scores["faithfulness"] == 1.0
    assert result.audit.llm_calls == 1


def test_hallucination_is_caught_and_retried(settings, retriever):
    cid = _cid(retriever)
    llm = FakeLLM([f"The Plus plan costs $35 per year. [{cid}]", f"The Plus plan costs $40 per year. [{cid}]"])
    result = answer_question(QUESTION, settings=settings, llm=llm, retriever=retriever)
    assert result.status == "answered"
    assert result.attempts == 2
    # The retry prompt tells the model exactly what was wrong.
    assert "not supported" in llm.calls[1][-1]["content"]


def test_persistent_hallucination_is_flagged(settings, retriever):
    llm = FakeLLM([f"It costs $99 per year. [{_cid(retriever)}]"])
    result = answer_question(QUESTION, settings=settings, llm=llm, retriever=retriever)
    assert result.status == "flagged"
    assert result.attempts == settings.max_retries + 1


def test_off_topic_question_is_refused_without_an_llm_call(settings, retriever):
    llm = FakeLLM()
    result = answer_question("Who won the cricket world cup?", settings=settings, llm=llm, retriever=retriever)
    assert result.status == "refused"
    assert result.answer == REFUSAL
    assert llm.calls == []  # no tokens spent
    assert result.audit.total_tokens == 0


def test_pii_never_reaches_the_model(settings, retriever):
    llm = FakeLLM()
    question = "I'm priya@example.com. How do I export a notebook as PDF?"
    result = answer_question(question, settings=settings, llm=llm, retriever=retriever)
    sent = " ".join(m["content"] for m in llm.calls[0])
    assert "priya@example.com" not in sent
    assert result.pii_found == {"EMAIL": 1}
    assert "priya@example.com" not in result.question


def test_extractive_demo_model_answers_from_the_docs(settings, retriever):
    result = answer_question("How long do deleted notes stay in the Trash?", settings=settings,
                             llm=FakeLLM(), retriever=retriever)
    assert result.status == "answered"
    assert "30 days" in result.answer

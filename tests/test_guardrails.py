from grounded_qa.guardrails import REFUSAL, check_answer


def _billing(retriever):
    return retriever.search("Plus plan price per year storage")


def test_grounded_answer_passes(retriever):
    chunks = _billing(retriever)
    cid = chunks[0].id
    report = check_answer(f"The Plus plan costs $4 per month or $40 per year. [{cid}]", chunks)
    assert report.faithfulness == 1.0
    assert report.passed(0.8)


def test_invented_number_fails(retriever):
    chunks = _billing(retriever)
    cid = chunks[0].id
    report = check_answer(f"The Plus plan costs $35 per year. [{cid}]", chunks)
    assert report.faithfulness == 0.0
    assert not report.passed(0.8)
    assert "not supported" in report.feedback()


def test_missing_and_unknown_citations_fail(retriever):
    chunks = _billing(retriever)
    assert not check_answer("The Plus plan costs $40 per year.", chunks).passed(0.8)
    report = check_answer("The Plus plan costs $40 per year. [made-up#9]", chunks)
    assert report.unknown_citations == ["made-up#9"]
    assert not report.passed(0.8)


def test_refusal_is_accepted(retriever):
    report = check_answer(REFUSAL, _billing(retriever))
    assert report.refused and report.passed(0.8)

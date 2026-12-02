def test_finds_the_billing_passage(retriever):
    top = retriever.search("How much does the Plus plan cost per year?")[0]
    assert top.source == "plans-and-billing.md"
    assert "$40 per year" in top.text
    assert top.score >= 0.6


def test_off_topic_question_scores_low(retriever):
    results = retriever.search("What is the best pizza topping?")
    assert not results or results[0].score < 0.6


def test_chunks_have_citation_ids(retriever):
    ids = {c.id for c in retriever.chunks}
    assert "plans-and-billing#2" in ids
    assert all("#" in i for i in ids)

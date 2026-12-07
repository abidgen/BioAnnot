"""pubmed_text: relevance decides what fits, PMID order decides the rendering."""

from tests.pipeline_fakes import import_pipeline

pipeline = import_pipeline()


def _abs(pmid, words):
    return {"pmid": pmid, "abstract": " ".join(["w"] * words)}


def test_same_papers_in_any_order_give_the_same_prompt():
    a, b, c = _abs("30000001", 10), _abs("20000002", 10), _abs("10000003", 10)
    assert pipeline.pubmed_text([a, b, c], 5000) == pipeline.pubmed_text([c, a, b], 5000)


def test_rendered_sorted_by_pmid_numerically():
    text = pipeline.pubmed_text([_abs("9999999", 3), _abs("10000000", 3)], 5000)
    assert text.index("PMID:9999999") < text.index("PMID:10000000")


def test_budget_keeps_the_most_relevant_papers():
    # Relevance order: high-PMID paper first. Budget fits only two abstracts
    # (11 words each incl. "PMID:x"); the least relevant one is dropped even
    # though it has the lowest PMID.
    ranked = [_abs("30000001", 10), _abs("20000002", 10), _abs("10000003", 10)]
    text = pipeline.pubmed_text(ranked, 22)
    assert "PMID:10000003" not in text
    assert "PMID:30000001" in text and "PMID:20000002" in text
    assert len(text.split()) <= 22


def test_oversized_first_abstract_is_still_kept():
    text = pipeline.pubmed_text([_abs("30000001", 50), _abs("20000002", 5)], 20)
    assert "PMID:30000001" in text and "PMID:20000002" not in text


def test_empty():
    assert pipeline.pubmed_text([], 5000) == ""

"""Evidence status contract (plan Step 1a) — per-source semantics."""

import pytest

from src import evidence as ev


def test_failed_and_refused_are_never_cacheable():
    assert not ev.is_cacheable("failed")
    assert not ev.is_cacheable("refused")
    assert all(ev.is_cacheable(s) for s in ev.STATUSES - {"failed", "refused"})


def test_envelope_validates_status():
    assert ev.envelope("ok", {"x": 1}) == {"status": "ok", "data": {"x": 1}}
    with pytest.raises(ValueError):
        ev.envelope("maybe")


def test_zero_pubmed_abstracts_is_unavailable_not_observed_zero():
    assert ev.classify_pubmed({"pmids": [], "abstracts": []}) == "unavailable"
    assert ev.classify_pubmed({"abstracts": [{"pmid": "1"}]}) == "ok"


def test_tractability_distinguishes_no_target_from_no_bucket():
    assert ev.classify_tractability([], target_found=False) == "unavailable"
    assert ev.classify_tractability([], target_found=True) == "observed_zero"
    assert ev.classify_tractability([{"id": "x"}], target_found=True) == "ok"


def test_gtex_missing_table_is_failed_missing_gene_unavailable():
    assert ev.classify_gtex(False, False) == "failed"
    assert ev.classify_gtex(True, False) == "unavailable"
    assert ev.classify_gtex(True, True) == "ok"


def test_cellxgene_disabled_is_skipped():
    assert ev.classify_cellxgene({}, enabled=False) == "skipped"
    assert ev.classify_cellxgene({}) == "unavailable"


def test_has_failure_reads_status_map():
    record = {}
    ev.record_status(record, "string", "ok")
    assert not ev.has_failure(record)
    ev.record_status(record, "gtex", "failed")
    assert ev.has_failure(record)

"""OpenTargets tractability → structured druggability score (src/tractability.py)."""

import pytest

from src.tractability import (
    attach_tractability,
    bucket_score,
    tractability_score,
)


@pytest.mark.parametrize("bucket_id,expected", [
    ("Approved Drug", 1.0),
    ("Advanced Clinical", 0.9),
    ("Phase 1 Clinical", 0.8),
    ("Structure with Ligand", 0.55),
    ("High-Quality Ligand", 0.5),
    ("High-Quality Pocket", 0.45),
    ("Med-Quality Pocket", 0.35),
    ("Druggable Family", 0.3),
    ("UniProt loc high conf", 0.4),
    ("GO CC med conf", 0.3),
    ("Human Protein Atlas loc", 0.25),
    ("Small Molecule Binder", 0.4),
    ("UniProt Ubiquitination", 0.3),
])
def test_bucket_scores_by_precedence(bucket_id, expected):
    assert bucket_score(bucket_id) == expected


def test_unknown_bucket_gets_weak_positive_not_zero():
    # A relabeled / newly added bucket must still count, not silently vanish.
    assert bucket_score("Some Future Bucket") == 0.2


def test_bucket_score_is_case_insensitive():
    assert bucket_score("approved drug") == 1.0


def test_tractability_score_is_the_max_bucket():
    buckets = [
        {"id": "Druggable Family", "modality": "SM"},
        {"id": "Approved Drug", "modality": "SM"},
        {"id": "High-Quality Pocket", "modality": "SM"},
    ]
    assert tractability_score(buckets) == 1.0


@pytest.mark.parametrize("buckets", [None, []])
def test_tractability_score_empty_is_zero(buckets):
    assert tractability_score(buckets) == 0.0


def test_attach_writes_zeroed_summary_when_absent():
    merged = {}
    attach_tractability(merged, [])
    assert merged["tractability"] == {
        "score": 0.0, "top_bucket": "", "modalities": [], "buckets": []}


def test_attach_summarizes_score_top_and_modalities():
    merged = {}
    buckets = [
        {"id": "High-Quality Pocket", "modality": "SM"},
        {"id": "Approved Drug", "modality": "SM"},
        {"id": "GO CC high conf", "modality": "AB"},
    ]
    attach_tractability(merged, buckets)
    t = merged["tractability"]
    assert t["score"] == 1.0                     # Approved Drug wins
    assert t["top_bucket"] == "Approved Drug"
    # Modalities are expanded and de-duplicated, in first-seen order.
    assert t["modalities"] == ["small molecule", "antibody"]
    assert t["buckets"] == buckets


def test_attach_drops_idless_buckets():
    merged = {}
    attach_tractability(merged, [{"id": "", "modality": "SM"},
                                 {"modality": "AB"},
                                 {"id": "Approved Drug", "modality": "SM"}])
    assert [b["id"] for b in merged["tractability"]["buckets"]] == ["Approved Drug"]
    assert merged["tractability"]["score"] == 1.0

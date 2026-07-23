"""PubMed query construction and the low-yield backfill (src/fetchers/pubmed.py).

Mocks _esearch to capture the exact Entrez term strings, so these assert the
query *shape* — gene anchoring, alias expansion, absence of the generic "disease"
catch-all, and backfill ordering — without touching the network.
"""

import asyncio

import pytest

from src.config import config
from src.fetchers import pubmed as pm
from src.utils import broad_query_clause, build_disease_payload


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Fixed disease context, no alias cache unless a test supplies one."""
    monkeypatch.setattr(
        pm, "load_disease_context",
        lambda: {"context": "neuroblastoma",
                 "pubmed_query_terms": ["neuroblastoma", "nbl"],
                 "scoring_terms": {"neuroblastoma"}},
    )
    monkeypatch.setattr(pm, "load_cached_gene_aliases", lambda gene: None)
    monkeypatch.setattr(config, "pubmed_include_gene_field", False)
    yield


def _capture(results_by_term):
    """Stub _esearch that records terms and replays canned ID lists in order."""
    calls = []
    seq = list(results_by_term)

    async def _esearch(term, retmax):
        calls.append(term)
        return seq[len(calls) - 1]
    return _esearch, calls


# --- query shape ---

def test_gene_clause_without_aliases():
    assert pm.build_gene_clause("GPC2") == "GPC2[tiab]"


def test_gene_clause_with_aliases(monkeypatch):
    monkeypatch.setattr(pm, "load_cached_gene_aliases",
                        lambda gene: ["B7-H3", "glypican 2"])
    assert pm.build_gene_clause("CD276") == (
        'CD276[tiab] OR "B7-H3"[tiab] OR "glypican 2"[tiab]'
    )


def test_gene_clause_includes_gene_field_when_enabled(monkeypatch):
    monkeypatch.setattr(config, "pubmed_include_gene_field", True)
    monkeypatch.setattr(pm, "load_cached_gene_aliases", lambda gene: ["B7-H3"])
    assert pm.build_gene_clause("CD276") == (
        'CD276[tiab] OR "B7-H3"[tiab] OR CD276[gene]'
    )


def test_primary_term_is_gene_anchored_and_has_no_generic_disease(monkeypatch):
    monkeypatch.setattr(pm, "load_cached_gene_aliases", lambda gene: ["B7-H3"])
    esearch, calls = _capture([[str(1000000 + i) for i in range(20)]])
    monkeypatch.setattr(pm, "_esearch", esearch)

    _run(pm.search_pmids("CD276", max_results=50, limit=20))
    assert len(calls) == 1                      # no backfill needed
    assert calls[0] == (
        '(CD276[tiab] OR "B7-H3"[tiab]) AND (neuroblastoma OR nbl)'
    )
    # The generic catch-all that admitted off-target papers must be gone.
    assert "disease" not in calls[0]


# --- low-yield backfill ---

def test_backfill_fires_when_under_limit(monkeypatch):
    tight = ["10000001", "10000002"]
    broad = ["10000002", "10000003", "10000004"]   # note the overlap
    esearch, calls = _capture([tight, broad])
    monkeypatch.setattr(pm, "_esearch", esearch)

    out = _run(pm.search_pmids("B4GALNT1", max_results=50, limit=4))
    assert len(calls) == 2
    assert "disease" in calls[1]                  # broad query re-adds the catch-all
    assert calls[1].startswith("B4GALNT1[gene] AND (")
    # Tight hits keep the leading slots; overlap is not duplicated.
    assert out == ["10000001", "10000002", "10000003", "10000004"]


def test_no_backfill_when_limit_met(monkeypatch):
    esearch, calls = _capture([[str(10000000 + i) for i in range(5)]])
    monkeypatch.setattr(pm, "_esearch", esearch)
    out = _run(pm.search_pmids("MYCN", max_results=50, limit=5))
    assert len(calls) == 1
    assert len(out) == 5


def test_result_truncated_to_limit(monkeypatch):
    esearch, _ = _capture([[str(10000000 + i) for i in range(30)]])
    monkeypatch.setattr(pm, "_esearch", esearch)
    assert len(_run(pm.search_pmids("MYCN", max_results=50, limit=20))) == 20


def test_invalid_pmids_dropped_and_can_trigger_backfill(monkeypatch):
    # "abc"/"12" fail validate_pmids, dropping the tight set below the limit.
    esearch, calls = _capture([["10000001", "abc", "12"], ["10000009"]])
    monkeypatch.setattr(pm, "_esearch", esearch)
    out = _run(pm.search_pmids("X", max_results=50, limit=2))
    assert len(calls) == 2
    assert out == ["10000001", "10000009"]


# --- the generic-term split in src/utils.py ---

def test_payload_query_terms_exclude_generic_disease():
    payload = build_disease_payload("neuroblastoma", ["neuroblastoma", "NBL"])
    assert "disease" not in payload["pubmed_query_terms"]


def test_broad_clause_appends_generic_disease_once():
    payload = build_disease_payload("neuroblastoma", ["neuroblastoma", "NBL"])
    clause = broad_query_clause(payload)
    assert clause.endswith("OR disease")
    assert clause.count("disease") == 1


def test_broad_clause_does_not_double_generic_for_generic_context():
    # A context that is literally "disease" must not yield "disease OR disease".
    payload = build_disease_payload("disease", ["disease"])
    assert broad_query_clause(payload) == "disease"

"""Tests for auto-derived PubMed gene aliases (src/gene_aliases.py).

Both the NCBI Gene lookup and the LLM expansion are mocked, so these are
deterministic and offline. The real symbol→alias mappings (CD276 → B7-H3, etc.)
are verified live, not here — mocking the LLM would make such assertions
tautological.
"""

import asyncio
import json

import pytest

from src import gene_aliases as ga
from src.config import config


# Captured before the autouse fixture stubs it, so a test can exercise the real
# aggregator's failure handling.
_REAL_COOCCURRENCE_COUNTS = ga._cooccurrence_counts


def _run(coro):
    return asyncio.run(coro)


def _fake_ncbi(aliases, description):
    async def _call(gene):
        return list(aliases), description
    return _call


def _fake_llm(aliases):
    async def _call(*args, **kwargs):
        return {"search_aliases": list(aliases)}, {}
    return _call


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Per-test cache dir and clean config, with network stubs that must be opted into."""
    monkeypatch.setattr(config, "gene_aliases_cache_dir", str(tmp_path))
    monkeypatch.setattr(config, "auto_gene_aliases", True)
    monkeypatch.setattr(config, "refresh_gene_aliases", False)
    monkeypatch.setattr(config, "gene_alias_max", 8)
    monkeypatch.setattr(config, "semaphore_limit", 3)
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases",
                        lambda g: (_ for _ in ()).throw(AssertionError("NCBI fetched")))
    monkeypatch.setattr(ga, "call_tool",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM called")))
    # Default: every candidate co-occurs with an equal count, so ordering collapses
    # to source order (NCBI-then-LLM). Tiering tests override with _validates/_counts.
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates_all)
    yield


async def _validates_all(gene, candidates):
    return {c.strip().lower(): 1 for c in candidates}, []


def _validates(*passing, failures=()):
    """Stub counts where only ``passing`` aliases co-occur, all with equal count."""
    allow = {p.lower() for p in passing}

    async def _check(gene, candidates):
        return ({c.strip().lower(): 1 for c in candidates
                 if c.strip().lower() in allow}, list(failures))
    return _check


def _counts(**by_alias):
    """Stub counts with explicit per-alias values (kwargs are lowercased keys)."""
    async def _check(gene, candidates):
        return ({c.strip().lower(): by_alias[c.strip().lower()]
                 for c in candidates
                 if by_alias.get(c.strip().lower())}, [])
    return _check


# --- merge/union semantics ---

def test_union_order_ncbi_then_description_then_llm(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3", "B7H3"], "CD276 molecule"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["4Ig-B7-H3"]))
    out = _run(ga._ensure_one("CD276"))
    assert out == ["B7-H3", "B7H3", "CD276 molecule", "4Ig-B7-H3"]


def test_symbol_excluded_and_dupes_dropped(monkeypatch):
    # The symbol is searched separately; casing-insensitive dedupe across sources.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["GPC2", "glypican 2"], "glypican 2"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["GLYPICAN 2", "glypican-2"]))
    out = _run(ga._ensure_one("GPC2"))
    assert out == ["glypican 2", "glypican-2"]


def test_alias_cap_applied(monkeypatch):
    monkeypatch.setattr(config, "gene_alias_max", 2)
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["a", "b", "c"], "d"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["e"]))
    assert _run(ga._ensure_one("X")) == ["a", "b"]


def test_description_only_when_no_ncbi_aliases(monkeypatch):
    # GPC2's real case: NCBI lists no aliases, the description is the useful name.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi([], "glypican 2"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    assert _run(ga._ensure_one("GPC2")) == ["glypican 2"]


# --- tier ordering + zero-count drops ---

def test_tier_order_ncbi_then_llm_noncooccurring_dropped(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases",
                        _fake_ncbi(["MODED", "N-myc", "FGLDS1"], "MYCN proto-oncogene"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["v-myc myelocytomatosis"]))
    # Only the real synonyms co-occur with the symbol.
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _validates("n-myc", "v-myc myelocytomatosis"))
    out = _run(ga._ensure_one("MYCN"))
    # tier 1: N-myc | tier 2: v-myc… | MODED/FGLDS1/description dropped outright.
    assert out == ["N-myc", "v-myc myelocytomatosis"]


def test_case_variant_of_ncbi_alias_is_deduped(monkeypatch):
    # "N-Myc" from the LLM is the same alias as NCBI's "N-myc"; the NCBI spelling
    # wins and the variant does not consume a second slot.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["N-myc"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["N-Myc"]))
    assert _run(ga._ensure_one("MYCN")) == ["N-myc"]


def test_cap_trims_disease_acronyms_before_real_synonyms(monkeypatch):
    # The regression this tiering exists to prevent: an NCBI-first order would cap
    # away the validated protein names and keep the disease acronyms.
    monkeypatch.setattr(config, "gene_alias_max", 2)
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases",
                        _fake_ncbi(["FGLDS1", "MODED", "MPAPA", "ODED", "N-myc"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["NMYC protein"]))
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _validates("n-myc", "nmyc protein"))
    assert _run(ga._ensure_one("MYCN")) == ["N-myc", "NMYC protein"]


def test_noncooccurring_dropped_from_both_sources(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["GALGT"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["GD2 synthase", "made up name"]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates("gd2 synthase"))
    out = _run(ga._ensure_one("B4GALNT1"))
    assert out == ["GD2 synthase"]            # GALGT and the invention both go
    rec = json.loads(ga.gene_aliases_cache_path("B4GALNT1").read_text())
    assert rec["provenance"]["dropped_no_cooccurrence"] == {
        "GALGT": "ncbi", "made up name": "llm",
    }


def test_tiers_recorded_in_cache(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3", "JUNK"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["CD276 antigen"]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates("b7-h3", "cd276 antigen"))
    _run(ga._ensure_one("CD276"))
    rec = json.loads(ga.gene_aliases_cache_path("CD276").read_text())
    assert rec["alias_tiers"] == {
        "B7-H3": {"tier": 1, "count": 1},
        "CD276 antigen": {"tier": 2, "count": 1},
    }
    assert rec["provenance"]["dropped_no_cooccurrence"] == {"JUNK": "ncbi"}


def test_all_dropped_yields_empty_alias_list(monkeypatch):
    # Legitimate outcome: search_pmids falls back to the bare symbol, exactly as
    # for a gene with no aliases at all. The cache is still written.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["CD276 antigen"]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates())
    assert _run(ga._ensure_one("CD276")) == []
    rec = json.loads(ga.gene_aliases_cache_path("CD276").read_text())
    assert rec["aliases"] == []
    assert rec["alias_tiers"] == {}
    assert set(rec["provenance"]["dropped_no_cooccurrence"]) == {"B7-H3", "CD276 antigen"}


def test_empty_alias_cache_gives_bare_symbol_query(monkeypatch):
    # The empty list must round-trip as [] so build_gene_clause emits just the
    # symbol — the same query a gene with no aliases at all would get.
    from src.fetchers import pubmed as pm
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates())
    _run(ga._ensure_one("CD276"))
    assert ga.load_cached_gene_aliases("CD276") == []
    monkeypatch.setattr(config, "pubmed_include_gene_field", False)
    monkeypatch.setattr(pm, "load_cached_gene_aliases", ga.load_cached_gene_aliases)
    assert pm.build_gene_clause("CD276") == "CD276[tiab]"


# --- count-ranked ordering within a tier ---

def test_tier1_sorted_by_count_descending(monkeypatch):
    # The real MYCN case: FGLDS1 co-occurs (MYCN causes Feingold syndrome) so it
    # reaches tier 1, but only rarely — counting must sink it below real names.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases",
                        _fake_ncbi(["FGLDS1", "bHLHe37", "N-myc"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _counts(fglds1=2, bhlhe37=40, **{"n-myc": 900}))
    assert _run(ga._ensure_one("MYCN")) == ["N-myc", "bHLHe37", "FGLDS1"]


def test_cap_keeps_highest_count_within_tier(monkeypatch):
    monkeypatch.setattr(config, "gene_alias_max", 2)
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases",
                        _fake_ncbi(["FGLDS1", "bHLHe37", "N-myc"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _counts(fglds1=2, bhlhe37=40, **{"n-myc": 900}))
    # bHLHe37 retained ahead of FGLDS1 despite coming later in NCBI's list.
    assert _run(ga._ensure_one("MYCN")) == ["N-myc", "bHLHe37"]


def test_equal_counts_keep_source_order(monkeypatch):
    # Sort is stable, so ties fall back to NCBI order rather than shuffling.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["a", "b", "c"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _counts(a=5, b=5, c=5))
    assert _run(ga._ensure_one("X")) == ["a", "b", "c"]


def test_tier2_sorted_by_count_but_never_outranks_tier1(monkeypatch):
    # A high-count LLM alias still sits below a low-count NCBI one: tier wins.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["rare"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["common", "commoner"]))
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _counts(rare=1, common=50, commoner=99))
    assert _run(ga._ensure_one("X")) == ["rare", "commoner", "common"]


def test_counts_persisted_in_provenance(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["hi", "lo"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _counts(hi=99, lo=3))
    _run(ga._ensure_one("X"))
    rec = json.loads(ga.gene_aliases_cache_path("X").read_text())
    assert rec["provenance"]["cooccurrence_counts"] == {"hi": 99, "lo": 3}
    assert rec["alias_tiers"]["hi"]["count"] == 99


def test_check_outage_drops_everything_and_warns(monkeypatch, caplog):
    # Consequence of dropping count-0 aliases: if the co-occurrence checks are
    # unreachable, nothing validates and every alias goes, silently reverting the
    # gene to a bare-symbol query. _cooccurrence_counts must warn so a degraded
    # derivation is distinguishable from a genuinely alias-less gene.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["CD276 antigen"]))
    # Exercise the real aggregator (the fixture stubs it) over a failing per-alias
    # call. ValueError isn't in @retry's retryable set, so this fails fast.
    monkeypatch.setattr(ga, "_cooccurrence_counts", _REAL_COOCCURRENCE_COUNTS)

    async def _boom(client, gene, alias):
        raise ValueError("entrez unreachable")
    monkeypatch.setattr(ga, "_cooccurrence_count", _boom)

    with caplog.at_level("WARNING", logger="bio_annot.gene_aliases"):
        out = _run(ga._ensure_one("CD276"))
    assert out == []
    assert "co-occurrence checks failed" in caplog.text


# --- graceful degradation ---

def test_llm_failure_keeps_ncbi_aliases(monkeypatch):
    async def _boom(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], "CD276 molecule"))
    monkeypatch.setattr(ga, "call_tool", _boom)
    assert _run(ga._ensure_one("CD276")) == ["B7-H3", "CD276 molecule"]


def test_ncbi_failure_keeps_llm_aliases(monkeypatch):
    async def _boom(gene):
        raise RuntimeError("entrez down")
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _boom)
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["GD2 synthase"]))
    assert _run(ga._ensure_one("B4GALNT1")) == ["GD2 synthase"]


def test_both_sources_empty_writes_empty_cache(monkeypatch):
    # Query still works on the bare symbol; cache records the (empty) result so we
    # don't re-derive every run.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi([], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    assert _run(ga._ensure_one("XYZ1")) == []
    assert ga.gene_aliases_cache_path("XYZ1").is_file()


# --- cache behavior ---

def test_cache_written_with_provenance(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], "CD276 molecule"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm(["4Ig-B7-H3"]))
    _run(ga._ensure_one("CD276"))
    rec = json.loads(ga.gene_aliases_cache_path("CD276").read_text())
    assert rec["gene"] == "CD276"
    assert rec["provenance"]["ncbi"] == ["B7-H3"]
    assert rec["provenance"]["llm"] == ["4Ig-B7-H3"]
    assert rec["schema_version"] == ga.CACHE_SCHEMA_VERSION


def test_warm_cache_noops(monkeypatch):
    # Stubs raise; a warm cache must not reach either source.
    ga.gene_aliases_cache_path("CD276").parent.mkdir(parents=True, exist_ok=True)
    ga.gene_aliases_cache_path("CD276").write_text(json.dumps({"aliases": ["B7-H3"]}))
    assert _run(ga._ensure_one("CD276")) is None
    assert ga.load_cached_gene_aliases("CD276") == ["B7-H3"]


def test_refresh_forces_rederive(monkeypatch):
    ga.gene_aliases_cache_path("CD276").parent.mkdir(parents=True, exist_ok=True)
    ga.gene_aliases_cache_path("CD276").write_text(json.dumps({"aliases": ["stale"]}))
    monkeypatch.setattr(config, "refresh_gene_aliases", True)
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    assert _run(ga._ensure_one("CD276")) == ["B7-H3"]


def test_load_missing_and_malformed_return_none(monkeypatch):
    assert ga.load_cached_gene_aliases("NOPE") is None
    path = ga.gene_aliases_cache_path("BAD")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert ga.load_cached_gene_aliases("BAD") is None


# --- ensure_gene_aliases (the startup hook) ---

def test_auto_disabled_noops(monkeypatch):
    monkeypatch.setattr(config, "auto_gene_aliases", False)
    _run(ga.ensure_gene_aliases(["CD276", "GPC2"]))  # stubs raise if reached
    assert ga.load_cached_gene_aliases("CD276") is None


def test_hook_derives_all_genes(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["alias"], "desc"))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    _run(ga.ensure_gene_aliases(["CD276", "GPC2"]))
    assert ga.load_cached_gene_aliases("CD276") == ["alias", "desc"]
    assert ga.load_cached_gene_aliases("GPC2") == ["alias", "desc"]


def test_hook_contains_per_gene_failure(monkeypatch):
    # One gene blowing up must not prevent the others from being derived.
    async def _selective(gene):
        if gene == "BOOM":
            raise RuntimeError("nope")
        return ["alias"], "desc"
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _selective)
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    _run(ga.ensure_gene_aliases(["BOOM", "GPC2"]))
    assert ga.load_cached_gene_aliases("GPC2") == ["alias", "desc"]
    # BOOM degrades to NCBI-less derivation rather than aborting the run.
    assert ga.load_cached_gene_aliases("BOOM") == []


# --- alias_resolution_summary (the run-report line) ---

def test_summary_counts_resolved_and_bare_symbol(monkeypatch):
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates("b7-h3"))
    _run(ga._ensure_one("CD276"))
    # Genuinely alias-less: every check ran, all returned zero.
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates())
    _run(ga._ensure_one("GPC2"))

    s = ga.alias_resolution_summary(["CD276", "GPC2"])
    assert (s["resolved"], s["bare_symbol"], s["degraded"]) == (1, 1, 0)


def test_summary_distinguishes_degraded_from_genuine_fallback(monkeypatch):
    # Both genes end with aliases == []; only the check_failures record separates
    # "no usable aliases" from "we could not tell".
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates())
    _run(ga._ensure_one("GENUINE"))
    monkeypatch.setattr(ga, "_cooccurrence_counts", _validates(failures=["B7-H3"]))
    _run(ga._ensure_one("DEGRADED"))

    assert ga.load_cached_gene_aliases("GENUINE") == []
    assert ga.load_cached_gene_aliases("DEGRADED") == []      # identical on the surface
    s = ga.alias_resolution_summary(["GENUINE", "DEGRADED"])
    assert s["bare_symbol"] == 1
    assert s["degraded"] == 1
    assert s["degraded_genes"] == ["DEGRADED"]


def test_summary_flags_partial_degradation(monkeypatch):
    # Resolved aliases but some checks errored → counted as resolved, flagged.
    monkeypatch.setattr(ga, "_fetch_ncbi_aliases", _fake_ncbi(["B7-H3", "other"], ""))
    monkeypatch.setattr(ga, "call_tool", _fake_llm([]))
    monkeypatch.setattr(ga, "_cooccurrence_counts",
                        _validates("b7-h3", failures=["other"]))
    _run(ga._ensure_one("CD276"))
    s = ga.alias_resolution_summary(["CD276"])
    assert s["resolved"] == 1
    assert s["partial_genes"] == ["CD276"]
    assert s["degraded"] == 0


def test_summary_counts_missing_cache(monkeypatch):
    s = ga.alias_resolution_summary(["NEVER_DERIVED"])
    assert s["no_cache"] == 1
    assert s["resolved"] == s["bare_symbol"] == s["degraded"] == 0


def test_related_antigens_never_feed_the_alias_cache():
    # Plan Step 3c: GD2 (an antigen B4GALNT1 synthesizes) must never become a
    # B4GALNT1 alias, or GD2-antigen literature would be attributed to the
    # enzyme via the PubMed query. The typed map lives in src.gene_identity and
    # the alias/query modules must not consume it.
    import ast
    from pathlib import Path

    for module in ("src/gene_aliases.py", "src/fetchers/pubmed.py"):
        tree = ast.parse(Path(module).read_text())
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert "src.gene_identity" not in imported, module
        assert not {"RELATED_ANTIGENS", "related_antigens"} & names, module

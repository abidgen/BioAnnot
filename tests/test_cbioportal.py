"""cBioPortal (plan Step 2): panel fetch (mocked HTTP) + statistics."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from scipy.stats import fisher_exact

from src import cbioportal as cb
from src.fetchers import cbioportal as fetcher

CFG = SimpleNamespace(cbioportal_min_profiled_samples=5, cbioportal_fdr_threshold=0.1,
                      cbioportal_hypermutation_tmb=0)


# --- fetcher ---------------------------------------------------------------

SAMPLES = [
    {"sampleId": "P1-B", "patientId": "P1", "sampleType": "Recurrence"},
    {"sampleId": "P1-A", "patientId": "P1", "sampleType": "Primary Solid Tumor"},
    {"sampleId": "P2-A", "patientId": "P2", "sampleType": "Primary Solid Tumor"},
    {"sampleId": "P3-Z", "patientId": "P3", "sampleType": "Metastatic"},
    {"sampleId": "P3-Y", "patientId": "P3", "sampleType": "Metastatic"},
]
MUTATIONS = [{"sampleId": "P1-A", "entrezGeneId": 1}, {"sampleId": "P1-B", "entrezGeneId": 2},
             {"sampleId": "P2-A", "entrezGeneId": 2}, {"sampleId": "P3-Y", "entrezGeneId": 3}]


def _client():
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/molecular-profiles"):
            return httpx.Response(200, json=[{"molecularProfileId": "s_mut",
                                              "molecularAlterationType": "MUTATION_EXTENDED"}])
        if path.endswith("/samples"):
            return httpx.Response(200, json=SAMPLES)
        if path.endswith("/gene-panel-data/fetch"):
            # P2 sequenced on a panel lacking gene 3; others whole-exome.
            return httpx.Response(200, json=[
                {"sampleId": s["sampleId"], "profiled": True,
                 "genePanelId": "small" if s["patientId"] == "P2" else None}
                for s in SAMPLES])
        if path.endswith("/gene-panels/small"):
            return httpx.Response(200, json={"genes": [{"entrezGeneId": 1},
                                                       {"entrezGeneId": 2}]})
        if path.endswith("/mutations/fetch"):
            wanted = set(json.loads(request.content)["entrezGeneIds"])
            return httpx.Response(200, json=[m for m in MUTATIONS
                                             if m["entrezGeneId"] in wanted])
        if path.endswith("/clinical-data"):
            return httpx.Response(200, json=[{"sampleId": "P1-A", "value": "80"}])
        return httpx.Response(404)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _snapshot(entrez):
    async def go():
        async with _client() as client:
            return await fetcher.fetch_panel_snapshot.__wrapped__(
                "study", entrez, ["MUTATION_EXTENDED"], client)
    return asyncio.run(go())


def test_one_sample_per_patient_primary_first_then_smallest_id():
    kept, dropped = fetcher.dedupe_samples(SAMPLES)
    assert [s["sampleId"] for s in kept] == ["P1-A", "P2-A", "P3-Y"]
    assert dropped == 2


def test_dedup_and_frequency_are_panel_independent():
    small = _snapshot({"A": 1, "B": 2})
    large = _snapshot({"A": 1, "B": 2, "C": 3})
    assert small["samples"] == large["samples"]
    assert cb.per_gene_frequency(small, "A") == cb.per_gene_frequency(large, "A")


def test_dropped_duplicate_sample_alteration_is_not_counted():
    snap = _snapshot({"B": 2})
    # P1-B (recurrence) carries the B mutation but P1-A was kept.
    assert cb.per_gene_frequency(snap, "B")["altered"] == 1


def test_panel_coverage_sets_the_denominator():
    snap = _snapshot({"C": 3})
    freq = cb.per_gene_frequency(snap, "C")
    assert freq["profiled"] == 2            # P2's panel lacks gene 3
    assert freq["altered"] == 1 and freq["status"] == "ok"


# --- statuses ---------------------------------------------------------------

MUT, CNA = "MUTATION_EXTENDED", "COPY_NUMBER_ALTERATION"


def _synthetic(profiled, altered, genes=None, cna=None):
    """Mutation-only snapshot; ``cna=(profiled, altered)`` adds a CNA type."""
    genes = genes or {g: i + 1 for i, g in enumerate(profiled)}
    by_type = {MUT: (profiled, altered), **({CNA: cna} if cna else {})}
    samples = sorted({s for p, _ in by_type.values() for v in p.values() for s in v})

    def ids(m):
        return {str(genes[g]): sorted(v) for g, v in m.items()}
    return {"study": "s", "profiles": [], "samples": [{"sampleId": s, "patientId": s}
                                                      for s in samples],
            "genes": genes, "alteration_types": sorted(by_type),
            "profiled": {t: ids(p) for t, (p, _) in by_type.items()},
            "altered": {t: ids(a) for t, (_, a) in by_type.items()},
            "tmb": {}}


def test_three_statuses_never_collapse():
    snap = _synthetic({"OK": ["s1", "s2"], "ZERO": ["s1", "s2"], "NP": []},
                      {"OK": ["s1"], "ZERO": [], "NP": []})
    assert cb.per_gene_frequency(snap, "OK")["status"] == "ok"
    assert cb.per_gene_frequency(snap, "ZERO")["status"] == "observed_zero"
    assert cb.per_gene_frequency(snap, "NP")["status"] == "not_profiled"
    assert cb.per_gene_frequency(snap, "MISSING")["status"] == "unavailable"


# --- pairwise statistics ----------------------------------------------------

def _random_snapshot(n_genes=6, n_samples=60, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_genes)]
    samples = [f"s{j:03d}" for j in range(n_samples)]
    prof = rng.random((n_genes, n_samples)) < 0.85
    alt = (rng.random((n_genes, n_samples)) < 0.3) & prof
    return genes, _synthetic(
        {g: [s for s, p in zip(samples, prof[i]) if p] for i, g in enumerate(genes)},
        {g: [s for s, a in zip(samples, alt[i]) if a] for i, g in enumerate(genes)})


def test_vectorized_tables_match_brute_force():
    genes, snap = _random_snapshot()
    _, P, A = cb.matrices(snap, genes)
    a, b, c, d, n = cb.contingency_tables(P, A)
    for i in range(len(genes)):
        for j in range(len(genes)):
            m = P[i] & P[j]
            assert n[i, j] == m.sum()
            assert a[i, j] == (A[i] & A[j] & m).sum()
            assert b[i, j] == (A[i] & ~A[j] & m).sum()
            assert c[i, j] == (~A[i] & A[j] & m).sum()
            assert d[i, j] == (~A[i] & ~A[j] & m).sum()


def test_fisher_uses_uncorrected_counts_and_or_is_separate():
    genes, snap = _random_snapshot()
    row = cb.pairwise_stats(snap, genes, 5, 0.1)[0]
    t = row["table"]
    raw = [[t["both"], t["a_only"]], [t["b_only"], t["neither"]]]
    assert row["fisher_p"] == pytest.approx(fisher_exact(raw)[1])
    corrected = ((t["both"] + .5) * (t["neither"] + .5)) / ((t["a_only"] + .5) * (t["b_only"] + .5))
    assert row["odds_ratio_corrected"] == pytest.approx(corrected)
    assert "Haldane" in row["or_estimator"]
    lo, hi = row["or_ci95_corrected"]
    assert lo < row["odds_ratio_corrected"] < hi


def test_bh_fdr_known_values():
    # sorted p = .01 .03 .04 .20 → p·n/rank = .04 .06 .0533 .20 → running min
    # from the top = .04 .0533 .0533 .20, mapped back to input order.
    q = cb.bh_fdr(np.array([0.01, 0.04, 0.03, 0.20]))
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.20])


def test_fdr_changes_which_pairs_are_flagged():
    # Strong co-occurrence pair + many null pairs: some raw p < 0.1 lose
    # significance after BH across the whole eligible family.
    genes, snap = _random_snapshot(n_genes=12, n_samples=40, seed=3)
    rows = [r for r in cb.pairwise_stats(snap, genes, 5, 0.1) if r["eligible"]]
    raw_flagged = {(r["gene_a"], r["gene_b"]) for r in rows if r["fisher_p"] <= 0.1}
    fdr_flagged = {(r["gene_a"], r["gene_b"]) for r in rows if r["significant_fdr"]}
    assert raw_flagged != fdr_flagged
    assert fdr_flagged <= raw_flagged


def test_ineligible_pairs_are_outside_the_family():
    snap = _synthetic({"A": ["s1", "s2"], "B": ["s1", "s2"]}, {"A": ["s1"], "B": []})
    (row,) = cb.pairwise_stats(snap, ["A", "B"], 5, 0.1)
    assert row["eligible"] is False and "fisher_p" not in row


def test_hypermutation_exclusion_is_opt_in_and_labeled():
    genes, snap = _random_snapshot()
    snap["tmb"] = {"s000": 100.0, "s001": 2.0}
    primary = cb.run_panel_analysis(snap, genes, CFG)
    assert "sensitivity_analysis" not in primary
    sens = cb.run_panel_analysis(snap, genes, SimpleNamespace(**{
        **vars(CFG), "cbioportal_hypermutation_tmb": 10}))
    assert sens["pairs"] == primary["pairs"]          # primary never filtered
    assert "Sensitivity analysis" in sens["sensitivity_analysis"]["label"]
    assert sens["sensitivity_analysis"]["excluded_samples"] == ["s000"]


def test_attach_is_an_envelope():
    merged = cb.attach_cbioportal({}, {"status": "observed_zero", "altered": 0,
                                       "profiled": 10, "frequency": 0.0}, "s")
    assert merged["cbioportal"]["status"] == "observed_zero"
    assert merged["cbioportal"]["data"]["profiled"] == 10


# --- per-alteration-type denominators (live check 2026-12-06) -----------------

def test_unprofiled_cna_is_not_counted_as_unaltered():
    # Mutations sequenced in s1..s4; copy number only in s1, s2. s1 amplified.
    snap = _synthetic({"MYCN": ["s1", "s2", "s3", "s4"]}, {"MYCN": []},
                      cna=({"MYCN": ["s1", "s2"]}, {"MYCN": ["s1"]}))
    freq = cb.per_gene_frequency(snap, "MYCN")
    assert (freq["altered"], freq["profiled"]) == (1, 2)   # not 1 of 4
    by = freq["by_alteration_type"]
    assert (by[MUT]["status"], by[MUT]["profiled"]) == ("observed_zero", 4)
    assert (by[CNA]["altered"], by[CNA]["profiled"]) == (1, 2)


def test_any_alteration_unions_types_over_fully_profiled_samples():
    snap = _synthetic({"A": ["s1", "s2", "s3"]}, {"A": ["s2", "s3"]},
                      cna=({"A": ["s1", "s2"]}, {"A": ["s1"]}))
    freq = cb.per_gene_frequency(snap, "A")
    # s1 (CNA) and s2 (mutation) altered; s3 lacks CNA profiling → excluded.
    assert (freq["altered"], freq["profiled"]) == (2, 2)


def test_per_type_analyses_are_separate_families():
    genes, snap = _random_snapshot()
    snap["alteration_types"] = [MUT, CNA]
    snap["profiled"][CNA] = snap["profiled"][MUT]
    snap["altered"][CNA] = {k: [] for k in snap["altered"][MUT]}
    result = cb.run_panel_analysis(snap, genes, CFG)
    assert set(result["by_alteration_type"]) == {MUT, CNA}
    assert result["by_alteration_type"][MUT]["pairs"] == result["pairs"]
    assert "every alteration type" in result["cohort"]["cohort_policy"]


def test_single_type_has_no_per_type_block():
    genes, snap = _random_snapshot()
    assert "by_alteration_type" not in cb.run_panel_analysis(snap, genes, CFG)


def test_fetcher_keeps_profiles_per_type():
    snap = _snapshot({"A": 1})
    assert snap["alteration_types"] == [MUT]
    assert snap["profiled"][MUT]["1"] == ["P1-A", "P2-A", "P3-Y"]

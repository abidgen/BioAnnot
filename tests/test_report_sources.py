"""ChEMBL + ClinicalTrials.gov fetchers (mocked HTTP) and the report stage
(plan Steps 3b/3c), including the B4GALNT1 → GD2 related-antigen case."""

import asyncio
import json

import httpx
import pytest

from src.cache.layers import CachePolicy
from src.fetchers import chembl, clinicaltrials as ct
from src.gene_identity import related_antigens
from tests.pipeline_fakes import config as make_config, import_pipeline

pipeline = import_pipeline()


# --- ChEMBL ------------------------------------------------------------------

ACTS = [
    {"molecule_chembl_id": "M1", "pchembl_value": "8.1", "standard_type": "IC50",
     "standard_relation": "=", "assay_chembl_id": "A9", "assay_type": "B"},
    {"molecule_chembl_id": "M1", "pchembl_value": "7.0", "standard_type": "Ki",
     "standard_relation": "=", "assay_chembl_id": "A9", "assay_type": "B"},
    {"molecule_chembl_id": "M2", "pchembl_value": "6.5", "standard_type": "IC50",
     "standard_relation": "=", "assay_chembl_id": "A8", "assay_type": "F"},
    {"molecule_chembl_id": "M3", "pchembl_value": "9.0", "standard_type": "IC50",
     "standard_relation": "=", "assay_chembl_id": "A9", "assay_type": "B",
     "data_validity_comment": "Outside typical range"},
]


def _chembl_client(seen):
    def handler(request):
        seen.append(request.url)
        path, q = request.url.path, request.url.params
        if path.endswith("/target.json"):
            return httpx.Response(200, json={"targets": [{"target_chembl_id": "T1"}]})
        if path.endswith("/activity.json"):
            return httpx.Response(200, json={"activities": ACTS, "page_meta": {}})
        if path.endswith("/assay.json"):
            return httpx.Response(200, json={"assays": [
                {"assay_chembl_id": "A9", "confidence_score": 9},
                {"assay_chembl_id": "A8", "confidence_score": 8}]})
        if path.endswith("/molecule.json"):
            ids = q["molecule_chembl_id__in"].split(",")
            return httpx.Response(200, json={"molecules": [
                {"molecule_chembl_id": i, "pref_name": i.lower(), "max_phase": 2,
                 "molecule_properties": {"full_mwt": "300", "alogp": "2.1"}} for i in ids]})
        if path.endswith("/mechanism.json"):
            return httpx.Response(200, json={"mechanisms": [
                {"molecule_chembl_id": "CHEMBL5315068", "mechanism_of_action":
                 "Ganglioside GD2 binding agent", "action_type": "BINDING AGENT"}]})
        return httpx.Response(404)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _direct(min_conf, seen=None):
    async def go():
        async with _chembl_client(seen if seen is not None else []) as c:
            return await chembl.fetch_direct_target_evidence.__wrapped__("Q1", 6.0, min_conf, c)
    return asyncio.run(go())


def test_validity_comment_and_confidence_filters():
    out = _direct(9)
    assert {r["molecule_chembl_id"] for r in out["records"]} == {"M1"}
    assert out["summary"]["n_compounds"] == 1 and out["summary"]["best_pchembl"] == 8.1


def test_confidence_8_is_admitted_only_when_allowed_and_labeled():
    out = _direct(8)
    m2 = [r for r in out["records"] if r["molecule_chembl_id"] == "M2"]
    assert m2 and m2[0]["homology_assigned"] is True
    assert out["summary"]["homology_records"] == 1


def test_pchembl_convention_documented():
    # pChEMBL exists only for "=" records, so filtering on pchembl_value already
    # excludes ">"/"<"; relation is preserved so a convention change is visible.
    seen = []
    out = _direct(9, seen)
    act_req = next(u for u in seen if u.path.endswith("/activity.json"))
    assert act_req.params["pchembl_value__gte"] == "6.0"
    assert all(r["standard_relation"] == "=" for r in out["records"])


def test_physicochemical_not_admet():
    out = _direct(9)
    assert "physicochemical_properties" in out and "admet" not in json.dumps(out).lower()


def test_no_validated_accession_means_no_direct_lookup():
    assert asyncio.run(chembl.fetch_direct_target_evidence.__wrapped__(None, 6.0, 9)) == {}


def test_related_antigen_path_never_uses_the_gene_accession():
    seen = []

    async def go():
        async with _chembl_client(seen) as c:
            return await chembl.fetch_related_antigen_evidence.__wrapped__("CHEMBL3390823", c)
    out = asyncio.run(go())
    assert out["drugs"][0]["molecule_chembl_id"] == "CHEMBL5315068"
    assert not any(u.path.endswith("/target.json") for u in seen)


# --- ClinicalTrials.gov ------------------------------------------------------

def _study(nct, phase="PHASE2"):
    return {"protocolSection": {"identificationModule": {"nctId": nct, "briefTitle": nct},
                                "designModule": {"phases": [phase]},
                                "statusModule": {"overallStatus": "RECRUITING"}}}


def _trials_client():
    data = {"B4GALNT1": ([_study("NCT1")], 1),
            "GD2 synthase": ([_study("NCT1"), _study("NCT2")], 7),
            "GD2": ([_study("NCT9", "PHASE3")], 40)}

    def handler(request):
        studies, total = data.get(request.url.params["query.term"], ([], 0))
        return httpx.Response(200, json={"studies": studies, "totalCount": total})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _trials(terms):
    async def go():
        async with _trials_client() as c:
            return await ct.fetch_trials.__wrapped__(terms, "neuroblastoma", 2, c)
    return asyncio.run(go())


def test_partial_label_is_per_query_and_dedupe_by_nct():
    out = _trials(["B4GALNT1", "GD2 synthase"])
    labels = {q["query"]: q["label"] for q in out["queries"]}
    assert labels == {"B4GALNT1": "complete (1)", "GD2 synthase": "partial (top 2 of 7)"}
    assert [s["nct_id"] for s in out["studies"]] == ["NCT1", "NCT2"]
    nct1 = out["studies"][0]
    assert nct1["matched_queries"] == ["B4GALNT1", "GD2 synthase"]


# --- the report stage: B4GALNT1 / GD2 --------------------------------------

def test_b4galnt1_antigen_evidence_kept_separate(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "fetch_trials",
                        lambda terms, cond, n: ct.fetch_trials.__wrapped__(
                            terms, cond, n, _trials_client()))
    monkeypatch.setattr(pipeline, "load_cached_gene_aliases", lambda g: ["GD2 synthase"])
    cfg = make_config(tmp_path, enable_clinical_trials=True, clinical_trials_max_results=2,
                      disease_context="neuroblastoma")
    identity = {"hgnc_symbol": "B4GALNT1", "xrefs": {},
                "related_antigens": related_antigens("B4GALNT1")}
    record = {"modality": {"modality_class": "no_direct_modality"}}
    asyncio.run(pipeline.run_report_stage(
        "B4GALNT1", record, cfg, CachePolicy.from_config(cfg), identity,
        pipeline.RunContext()))
    trials = record["clinical_trials"]["data"]
    direct = {s["nct_id"] for s in trials["direct_target_evidence"]["studies"]}
    antigen = {s["nct_id"] for s in trials["related_antigen_evidence"]["studies"]}
    assert direct == {"NCT1", "NCT2"} and antigen == {"NCT9"}
    assert trials["related_antigen_evidence"]["relationships"][0]["antigen"] == "GD2"


def test_empty_chembl_for_antibody_target_does_not_imply_undruggable(monkeypatch, tmp_path):
    async def nothing(*a, **k):
        return {}
    monkeypatch.setattr(pipeline, "fetch_direct_target_evidence", nothing)
    cfg = make_config(tmp_path, enable_chembl=True)
    record = {"modality": {"modality_class": "antibody_accessible"}}
    asyncio.run(pipeline.run_report_stage(
        "CD276", record, cfg, CachePolicy.from_config(cfg), {}, pipeline.RunContext()))
    assert record["chembl"]["status"] == "unavailable"
    assert "says nothing about druggability" in record["chembl"]["data"]["note"]


def test_report_source_failure_is_recorded_not_raised(monkeypatch, tmp_path):
    async def boom(*a, **k):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(pipeline, "fetch_direct_target_evidence", boom)
    cfg = make_config(tmp_path, enable_chembl=True)
    record = {"modality": {"modality_class": "small_molecule"}}
    asyncio.run(pipeline.run_report_stage(
        "FGFR4", record, cfg, CachePolicy.from_config(cfg), {}, pipeline.RunContext()))
    assert record["chembl"]["status"] == "failed"
    assert record["evidence_status"]["chembl"] == "failed"


def test_report_sources_never_reach_the_score():
    from src.network import build_target_network, compute_priority_scores

    base = {"A": {"confidence": 0.9}}
    rich = {"A": {"confidence": 0.9, "chembl": {"status": "ok", "data": {"x": 1}},
                  "depmap": {"status": "ok", "data": {}},
                  "cbioportal": {"status": "ok", "data": {"frequency": 0.9}},
                  "clinical_trials": {"status": "ok", "data": {}}}}
    s1 = compute_priority_scores(build_target_network(base))[0]
    s2 = compute_priority_scores(build_target_network(rich))[0]
    assert s1["composite"] == pytest.approx(s2["composite"])

"""Deterministic claim provenance (V2 Phase 4A, src/claims.py).

Synthetic records and sources only. Nothing here may call a model or the network,
and the claim stage must leave records, scored fields, rankings and decision keys
exactly as they were.
"""

import asyncio
import copy
import json
import socket
from pathlib import Path

import pytest

from src import claims, llm
from src.cache.hashing import content_hash
from src.cache.layers import CachePolicy
from src.claims import ClaimInputs, build_claim_layer, cached_claim_layer, claim_id
from src.orchestrator import (SCORED_FIELDS, GeneInvestigation, available_actions,
                              manifest_key, render_state)
from tests.pipeline_fakes import config as make_config, fake_sources, import_pipeline, snap

pipeline = import_pipeline()


@pytest.fixture(autouse=True)
def _sealed(monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("network access in a claim-provenance test")

    async def no_model(*a, **k):
        raise AssertionError("model call in a claim-provenance test")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    monkeypatch.setattr(llm, "_call_with_fallback", no_model)


ABSTRACTS = [
    {"pmid": "11111111", "title": "FGFR4 in T cells", "abstract":
        "FGFR4 is expressed in the T cell compartment and activates FGFR4 signaling in "
        "neuroblastoma models.", "year": "2020", "journal": "J"},
    {"pmid": "22222222", "title": "A second paper", "abstract":
        "In neuroblastoma, FGFR4 binds FGF1 at the cell surface.", "year": "2021", "journal": "J"},
    {"pmid": "33333333", "title": "kinase activity in a title only", "abstract": "",
     "year": "2022", "journal": "J"},
]
SHOWN = "\n\n".join(f"PMID:{a['pmid']}\n{a['abstract']}" for a in ABSTRACTS)


def _record(**over):
    rec = {
        "functions": ["kinase activity", "binds ligand X"],
        "cellular_states": ["T cell", "CellxGene: B cell"],
        "disease_associations": [{"disease": "neuroblastoma", "role": "biomarker",
                                  "evidence_strength": "strong"}],
        "interactors": ["FGF1"],
        "druggability_notes": "Erdafitinib inhibits it. A sentence nobody extracted.",
        "pathway_details": [{"name": "Signaling by FGFR4", "reactome_id": "R-HSA-1",
                             "go_id": None, "provenance": "structured_supported",
                             "supporting_evidence": "activates FGFR4 signaling"}],
        "source_pmids": ["11111111", "22222222", "33333333", "44444444"],
        "confidence": 0.8, "evidence_status": {"pubmed": "ok"},
    }
    rec.update(over)
    return rec


def _snapshots():
    return {
        "pubmed": snap("pubmed", {"pmids": [a["pmid"] for a in ABSTRACTS],
                                  "abstracts": ABSTRACTS}, gene="FGFR4"),
        "uniprot": snap("uniprot", {"accession": "P22455", "function_text": "Has kinase activity.",
                                    "go_terms": [{"id": "GO:0004672", "aspect": "F",
                                                  "term": "kinase activity"}]}, gene="FGFR4"),
        "opentargets": snap("opentargets", {
            "ensembl_id": "ENSG00000160867",
            "pathways": [{"pathway": "Signaling by FGFR4", "pathwayId": "R-HSA-1"}],
            "disease_associations": [{"name": "neuroblastoma", "id": "EFO_0000621",
                                      "score": 0.5}]}, gene="FGFR4"),
        "cellxgene": snap("cellxgene", {"B cell": 0.1}, gene="FGFR4"),
    }


def _extractions(gated_uniprot=True):
    return {
        "pubmed": {"request_hash": "h-pubmed", "result_hash": "r1", "model": "m",
                   "confidence": 0.9, "gated": True, "result": {
                       "functions": [], "cellular_states": ["T cell"],
                       "disease_associations": [{"disease": "Neuroblastoma", "role": "biomarker"}],
                       "interactors": ["FGF1"], "druggability_notes": "Erdafitinib inhibits it.",
                       "pathways": [{"pathway": "Signaling by FGFR4"}]}},
        "uniprot": {"request_hash": "h-uniprot", "result_hash": "r2", "model": "m",
                    "confidence": 0.7, "gated": gated_uniprot,
                    "result": {"functions": ["kinase activity"]}},
    }


def _inputs(record=None, snapshots=None, extractions=None, shown=SHOWN):
    return ClaimInputs(gene="FGFR4", record=record or _record(),
                       snapshots=snapshots or _snapshots(),
                       extractions=extractions or _extractions(),
                       merge={"mode": "llm_merge", "request_hash": "m1",
                              "sources": ["pubmed", "uniprot"]},
                       shown_pubmed_text=shown)


def _claim(layer, field, text):
    return next(c for c in layer["claims"] if c["field"] == field and c["text"] == text)


# ── decomposition and IDs ────────────────────────────────────────────────────

def test_every_item_becomes_a_claim_and_none_is_dropped():
    layer = build_claim_layer(_inputs())
    rec = _record()
    expected = (len(rec["functions"]) + len(rec["cellular_states"])
                + len(rec["disease_associations"]) + len(rec["interactors"]) + 2
                + len(rec["pathway_details"]))
    assert sum(len(c["field_paths"]) for c in layer["claims"]) == expected
    assert {c["field"] for c in layer["claims"]} == set(claims.CLAIM_FIELDS)
    assert "pathways" in layer["excluded_fields"]


def test_claim_id_is_gene_field_and_normalized_text_only():
    assert claim_id("FGFR4", "functions", "Kinase  activity!") == \
        claim_id("fgfr4", "functions", "kinase activity")
    assert claim_id("FGFR4", "functions", "kinase activity") != \
        claim_id("FGFR4", "interactors", "kinase activity")
    assert claim_id("FGFR4", "functions", "TGF-β signalling") != \
        claim_id("FGFR4", "functions", "TGF-α signalling")


def test_reordering_lists_leaves_every_id_unchanged():
    rec = _record()
    shuffled = _record(functions=list(reversed(rec["functions"])),
                       cellular_states=list(reversed(rec["cellular_states"])))
    a = {c["claim_id"]: c["field_paths"] for c in build_claim_layer(_inputs(rec))["claims"]}
    b = {c["claim_id"]: c["field_paths"] for c in build_claim_layer(_inputs(shuffled))["claims"]}
    assert set(a) == set(b)
    moved = claim_id("FGFR4", "functions", "kinase activity")
    assert a[moved] == ["functions[0]"] and b[moved] == ["functions[1]"]


def test_editing_one_item_changes_only_its_id_and_duplicates_collapse():
    base = {c["claim_id"] for c in build_claim_layer(_inputs())["claims"]}
    edited = {c["claim_id"] for c in build_claim_layer(_inputs(_record(
        functions=["kinase activity", "binds ligand Y"])))["claims"]}
    assert len(base - edited) == len(edited - base) == 1
    dup = build_claim_layer(_inputs(_record(functions=["kinase activity", "Kinase activity"])))
    c = _claim(dup, "functions", "kinase activity")
    assert c["field_paths"] == ["functions[0]", "functions[1]"]


def test_same_inputs_give_an_identical_layer():
    assert build_claim_layer(_inputs()) == build_claim_layer(_inputs())


# ── lineage, merge lineage, attribution ──────────────────────────────────────

def test_unique_quote_match_and_structured_id():
    c = _claim(build_claim_layer(_inputs()), "pathway_details", "Signaling by FGFR4")
    assert c["lineage"]["status"] == "assembly"
    assert c["merge"]["status"] == "assembled_after_merge"
    by_kind = c["attribution"]["candidate_ids_by_kind"]
    assert by_kind == {"structured": ["R-HSA-1"], "literature": ["PMID:11111111"]}
    assert c["attribution"]["status"] == "unique"
    quote = next(s for s in c["candidate_sources"] if s["method"] == "quote_match")
    assert "activates FGFR4 signaling" in quote["excerpt"]


def test_multiple_matches_keep_every_pmid():
    c = _claim(build_claim_layer(_inputs()), "disease_associations",
               "neuroblastoma [role: biomarker]")
    lit = c["attribution"]["candidate_ids_by_kind"]["literature"]
    assert lit == ["PMID:11111111", "PMID:22222222"]
    assert c["attribution"]["status"] == "ambiguous"
    # A structured exact match never resolves an ambiguous set of PMIDs.
    assert "literature" not in (c["attribution"]["deterministic_choice"] or {})


def test_quote_in_two_abstracts_is_ambiguous_with_both_kept():
    rec = _record(pathway_details=[{"name": "Lit only", "reactome_id": None, "go_id": None,
                                    "provenance": "literature_only",
                                    "supporting_evidence": "neuroblastoma"}])
    c = _claim(build_claim_layer(_inputs(rec)), "pathway_details", "Lit only")
    assert c["attribution"]["candidate_ids_by_kind"]["literature"] == [
        "PMID:11111111", "PMID:22222222"]
    assert c["attribution"]["status"] == "ambiguous"


def test_elided_quote_matches_only_when_every_fragment_is_in_one_abstract():
    ok = _record(pathway_details=[{"name": "P", "reactome_id": None, "go_id": None,
                                   "provenance": "literature_only", "supporting_evidence":
                                   "expressed in the T cell compartment... activates FGFR4 signaling"}])
    c = _claim(build_claim_layer(_inputs(ok)), "pathway_details", "P")
    assert [s["method"] for s in c["candidate_sources"]] == ["quote_match_elided"]
    split = _record(pathway_details=[{"name": "P", "reactome_id": None, "go_id": None,
                                      "provenance": "literature_only", "supporting_evidence":
                                      "expressed in the T cell compartment... binds FGF1 at the"}])
    c = _claim(build_claim_layer(_inputs(split)), "pathway_details", "P")
    assert c["candidate_sources"] == []


def test_extraction_match_is_lineage_not_a_citation():
    layer = build_claim_layer(_inputs())
    c = _claim(layer, "druggability_notes", "Erdafitinib inhibits it.")
    assert c["lineage"] == {"status": "extraction_exact", "extractions": ["pubmed"],
                            "gated_extractions": ["pubmed"]}
    assert c["merge"]["status"] == "carried_verbatim"
    assert c["candidate_sources"] == [] and c["attribution"]["status"] == "lineage_only"
    assert all(c["verification"] is None for c in layer["claims"])
    assert "Phase 5" in layer["verification"]


def test_claim_in_no_extraction_is_kept_as_unresolved():
    c = _claim(build_claim_layer(_inputs()), "functions", "binds ligand X")
    assert c["lineage"]["status"] == "not_in_any_extraction"
    assert c["merge"]["status"] == "reworded_or_introduced_by_merge"
    assert c["attribution"]["status"] == "unresolved"


def test_match_only_in_an_ungated_extraction_is_flagged():
    c = _claim(build_claim_layer(_inputs(extractions=_extractions(gated_uniprot=False))),
               "functions", "kinase activity")
    assert c["lineage"]["extractions"] == ["uniprot"]
    assert "confidence gate" in c["lineage"]["note"]
    assert c["merge"]["status"] == "not_in_merge_input"


def test_search_scope_is_the_gated_matching_extraction():
    c = _claim(build_claim_layer(_inputs()), "functions", "kinase activity")
    assert c["attribution"]["search_scope"] == ["uniprot"]
    assert {s["source_id"] for s in c["candidate_sources"]
            if s["evidence_tier"] == "extraction_input"} == {"UniProt:P22455", "GO:0004672"}


# ── missing source material, tiers, invalid IDs ──────────────────────────────

def test_empty_abstract_and_missing_record_are_audited_never_cited():
    layer = build_claim_layer(_inputs())
    pm = layer["source_material"]["pubmed"]
    assert pm["shown_with_empty_abstract"] == ["PMID:33333333"]
    assert pm["cited_without_abstract_record"] == ["PMID:44444444"]
    assert pm["titles_shown_to_extractor"] is False
    for c in layer["claims"]:
        for s in c["candidate_sources"]:
            if s["evidence_tier"] == "extraction_input":
                assert s["source_id"] not in ("PMID:33333333", "PMID:44444444")
    assert set(layer["source_material"]["not_established"]) >= {
        "full_text", "go_evidence_codes", "opentargets_evidence_types", "evidence_type"}


def test_title_match_is_cached_metadata_and_never_counts():
    c = _claim(build_claim_layer(_inputs()), "functions", "kinase activity")
    assert "PMID:33333333" in c["attribution"]["cached_metadata_matches"]
    assert "PMID:33333333" not in str(c["attribution"]["candidate_ids_by_kind"])


def test_invalid_ids_are_rejected_and_the_claim_kept():
    rec = _record(pathway_details=[
        {"name": "Made up", "reactome_id": "R-HSA-999", "go_id": "GO:9999999",
         "provenance": "structured_unsupported", "supporting_evidence": ""}],
        cellular_states=["CellxGene: neuron"])
    layer = build_claim_layer(_inputs(rec))
    p = _claim(layer, "pathway_details", "Made up")
    assert {r["source_id"] for r in p["rejected_source_ids"]} == {"R-HSA-999", "GO:9999999"}
    assert p["candidate_sources"] == []
    x = _claim(layer, "cellular_states", "CellxGene: neuron")
    assert x["rejected_source_ids"][0]["source_id"] == "CellxGene:neuron"


def test_no_source_text_when_the_only_input_was_empty():
    empty = [{**a, "abstract": ""} for a in ABSTRACTS]
    snaps = {**_snapshots(), "pubmed": snap("pubmed", {"pmids": [], "abstracts": empty})}
    shown = "\n\n".join(f"PMID:{a['pmid']}\n" for a in empty)
    c = _claim(build_claim_layer(_inputs(snapshots=snaps, shown=shown)),
               "druggability_notes", "Erdafitinib inhibits it.")
    assert c["attribution"]["status"] == "no_source_text"


# ── cache ────────────────────────────────────────────────────────────────────

def test_cache_cold_then_warm_replay(tmp_path, monkeypatch):
    policy = CachePolicy(root=tmp_path)
    cold, hit = cached_claim_layer(policy, _inputs())
    assert not hit and len(list((tmp_path / "claims").glob("FGFR4_*.json"))) == 1
    monkeypatch.setattr(claims, "build_claim_layer",
                        lambda i: (_ for _ in ()).throw(AssertionError("rebuilt")))
    warm, hit = cached_claim_layer(policy, _inputs())
    assert hit and warm == cold


@pytest.mark.parametrize("change", ["record", "snapshot", "extraction", "shown_text",
                                    "disease", "rules"])
def test_cache_invalidates_on_every_declared_input(tmp_path, monkeypatch, change):
    policy = CachePolicy(root=tmp_path)
    cached_claim_layer(policy, _inputs())
    inputs = _inputs()
    if change == "record":
        inputs.record["interactors"] = ["FGF2"]
    elif change == "snapshot":
        inputs.snapshots["uniprot"] = snap("uniprot", {"accession": "P22455"}, gene="FGFR4")
    elif change == "extraction":
        inputs.extractions["pubmed"]["result_hash"] = "r-new"
    elif change == "shown_text":
        inputs.shown_pubmed_text = SHOWN[:-5]
    elif change == "disease":
        inputs.snapshots["pubmed"]["query"] = {"disease_context": "rhabdomyosarcoma"}
    else:
        monkeypatch.setattr(claims, "CLAIM_RULES_VERSION", claims.CLAIM_RULES_VERSION + 1)
    _, hit = cached_claim_layer(policy, inputs)
    assert not hit


def test_disabled_cache_never_writes(tmp_path):
    _, hit = cached_claim_layer(CachePolicy(root=tmp_path, enabled=False), _inputs())
    assert not hit and not (tmp_path / "claims").exists()


# ── pipeline glue: lineage reconstruction, run stage, invariance, off switch ──

def _fake_extract_call(monkeypatch, cfg):
    results = iter([
        {"gene_symbol": "TP53", "functions": ["from pubmed"], "pathways": [], "confidence": 0.9},
        {"gene_symbol": "TP53", "functions": ["from uniprot"], "pathways": [], "confidence": 0.8},
        {"gene_symbol": "TP53", "functions": ["from opentargets"], "pathways": [],
         "confidence": 0.7}])

    async def fake(*a, **k):
        return next(results), {"input_tokens": 1, "output_tokens": 1,
                               "model": cfg.extraction_model}
    monkeypatch.setattr(llm, "_call_with_fallback", fake)


def _tp53_sources():
    return fake_sources(
        uniprot={"accession": "P04637", "function_text": "Tumor suppressor."},
        opentargets={"ensembl_id": "ENSG00000141510", "approved_name": "tumor protein p53"},
        abstracts=[{"pmid": "12345678", "title": "t", "abstract": "TP53 is a tumor suppressor."}])


def test_reconstructed_hashes_name_the_stored_extractions(tmp_path, monkeypatch):
    cfg = make_config(tmp_path)
    sources = _tp53_sources()
    _fake_extract_call(monkeypatch, cfg)
    made = asyncio.run(pipeline.run_extract_stage("TP53", sources, cfg, CachePolicy(tmp_path / "c")))
    stored = [r["llm_request_hash"] for r in made.llm_records]

    async def no_model(*a, **k):
        raise AssertionError("reconstruction called a model")
    monkeypatch.setattr(llm, "_call_with_fallback", no_model)
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    mapping = asyncio.run(pipeline.reconstruct_extraction_sources("TP53", sources, cfg))
    assert list(mapping) == stored
    assert list(mapping.values()) == ["pubmed", "uniprot", "opentargets"]
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before


def _write_run(tmp_path, monkeypatch, cfg, records):
    run = tmp_path / "runs" / "20260101_000000"
    (run / "raw").mkdir(parents=True)
    (run / "final_annotations.json").write_text(json.dumps(records, indent=2))
    sources = _tp53_sources()
    _fake_extract_call(monkeypatch, cfg)
    made = asyncio.run(pipeline.run_extract_stage("TP53", sources, cfg,
                                                  CachePolicy(tmp_path / "made")))

    async def no_model(*a, **k):
        raise AssertionError("claim stage called a model")
    monkeypatch.setattr(llm, "_call_with_fallback", no_model)
    for gene in records:
        (run / "raw" / f"{gene}_raw.json").write_text(json.dumps(
            {"gene": gene, "sources": sources, "llm": made.llm_records}))
    return run


def _baseline_records():
    path = Path(__file__).parent / "fixtures" / "baseline_v1" / "nb" / "final_annotations.json"
    return json.loads(path.read_text())


def test_claim_stage_leaves_records_scores_ranking_and_decision_keys_unchanged(
        tmp_path, monkeypatch):
    from src import scoring
    from src.network import build_target_network

    cfg = make_config(tmp_path, enable_claim_provenance=True, enable_adaptive_loop=True)
    records = _baseline_records()
    run = _write_run(tmp_path, monkeypatch, cfg, records)
    final_before = (run / "final_annotations.json").read_bytes()

    def keys(recs):
        out = {}
        for g, r in recs.items():
            r = copy.deepcopy(r)
            offered = available_actions(cfg, r)
            out[g] = (manifest_key(g, r), [(a.name, a.param) for a in offered],
                      render_state(GeneInvestigation(g, r, {}), offered))
        return out

    def ranking(recs):
        return [(s["gene"], s["composite"]) for s in
                scoring.score(build_target_network(copy.deepcopy(recs)), cfg.disease_context)]

    scored = {g: content_hash({f: r.get(f) for f in SCORED_FIELDS}) for g, r in records.items()}
    keys_before, ranking_before = keys(records), ranking(records)

    policy = CachePolicy.from_config(cfg)
    out = asyncio.run(pipeline.run_claim_stage(run, cfg, policy))
    assert out == {"genes": len(records), "cache_hits": 0, "cache_misses": len(records)}

    after = json.loads((run / "final_annotations.json").read_bytes())
    assert (run / "final_annotations.json").read_bytes() == final_before
    assert {g: content_hash({f: r.get(f) for f in SCORED_FIELDS})
            for g, r in after.items()} == scored
    assert keys(after) == keys_before and ranking(after) == ranking_before
    written = {p.relative_to(tmp_path / "cache").parts[0]
               for p in (tmp_path / "cache").rglob("*.json")}
    assert written == {"claims"}  # no extract/merge/final/source/decision writes
    artifact = json.loads((run / "claim_provenance.json").read_text())
    assert artifact["report_only"] is True and set(artifact["genes"]) == set(records)

    again = asyncio.run(pipeline.run_claim_stage(run, cfg, policy))
    assert again["cache_hits"] == len(records) and again["cache_misses"] == 0


def test_feature_off_runs_nothing_and_writes_nothing(tmp_path, monkeypatch):
    cfg = make_config(tmp_path)
    assert cfg.enable_claim_provenance is False
    run = tmp_path / "run"
    run.mkdir()

    async def boom(*a, **k):
        raise AssertionError("claim stage ran while disabled")
    monkeypatch.setattr(pipeline, "run_claim_stage", boom)
    assert asyncio.run(pipeline.report_claim_provenance(run, cfg)) is None
    assert not (run / "claim_provenance.json").exists()
    assert not (tmp_path / "cache" / "claims").exists()


def test_a_failing_claim_stage_never_fails_the_run(tmp_path):
    cfg = make_config(tmp_path, enable_claim_provenance=True)
    assert asyncio.run(pipeline.report_claim_provenance(tmp_path / "missing", cfg)) is None

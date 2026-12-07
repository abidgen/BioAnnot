"""Five-layer cache tests (plan Step 1b), driven through the real pipeline path.

Only the network fetchers (``pipeline.SOURCE_SPECS``) and the raw API call
(``src.llm._call_api``) are faked; snapshots, the LLM cache scope, merge and
the assembly layer's dependency validation all run for real against tmp_path.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json

import pytest

from src import llm
from src.cache.layers import CachePolicy
from src.cache.sources import fetch_snapshot
from src.cache.store import CacheLayer, atomic_write_json, read_json
from tests.pipeline_fakes import World, import_pipeline

pipeline = import_pipeline()

@pytest.fixture
def world(monkeypatch, tmp_path):
    return World(monkeypatch, tmp_path)


# --- the walk down the layers ---

def test_cold_run_fetches_extracts_merges(world):
    result, stats = world.run()
    assert result["gene_symbol"] == "TP53"
    assert world.fetches["pubmed"] == world.fetches["uniprot"] == 1
    assert world.llm == {"pubmed": 1, "uniprot": 1, "opentargets": 1, "merge": 1}
    assert stats.genes_succeeded == 1 and stats.llm_calls == 4
    assert result["evidence_status"]["pubmed"] == "ok"
    assert result["evidence_status"]["tractability"] == "observed_zero"


def test_warm_run_is_an_assembly_hit(world):
    world.run()
    world.reset_counts()
    result, stats = world.run()
    assert result["_from_cache"] is True
    assert stats.genes_cached == 1
    assert sum(world.fetches.values()) == 0 and sum(world.llm.values()) == 0


def test_refetch_with_unchanged_content_reuses_extraction_and_merge(world):
    world.run()
    world.reset_counts()
    _, stats = world.run(force_refetch_sources=True)
    assert world.fetches["pubmed"] == 1          # snapshots re-fetched…
    assert sum(world.llm.values()) == 0          # …same content → same requests


def test_source_content_change_within_ttl_rejects_old_assembly(world):
    # Regression: the TTL check alone would serve the stale assembly.
    world.run()
    world.data["uniprot"]["function_text"] = "a different function text"
    asyncio.run(fetch_snapshot(
        CachePolicy.from_config(world.config(force_refetch_sources=True)),
        "uniprot", "TP53", pipeline.source_query("uniprot", "TP53", world.config()),
        lambda: asyncio.sleep(0, result=dict(world.data["uniprot"])),
        pipeline.SOURCE_SPECS["uniprot"][1],
    ))
    world.reset_counts()
    result, _ = world.run()
    assert "_from_cache" not in result
    assert world.llm["uniprot"] == 1   # changed content → new extraction request
    assert world.llm["pubmed"] == 0    # untouched sources stay cached


def test_literature_pathways_change_reassembles_with_merge_fixed(world):
    # PubMed below the gate → its record never reaches the merge, but its
    # literature_pathways still feed reconcile_pathways. Changing only those
    # must re-assemble while the merge call stays a cache hit.
    world.responses["pubmed"] = {"confidence": 0.3, "pathways": [
        {"pathway": "Apoptosis", "supporting_evidence": "q1"}]}
    first, _ = world.run()
    layer = CacheLayer(world.tmp / "cache", "extract")
    for path in layer.dir.glob("*.json"):
        record = read_json(path)
        if record["result"].get("functions") == ["pubmed"]:
            record["result"]["pathways"] = [
                {"pathway": "Cell cycle", "supporting_evidence": "q2"}]
            record["llm_result_hash"] = "changed"
            atomic_write_json(path, record)
    world.reset_counts()
    second, _ = world.run()
    assert world.llm["merge"] == 0
    def names(rec):  # literature-only names carry a NON-CANONICAL: prefix here
        return " ".join(rec["pathways"])
    assert "Cell cycle" in names(second) and "Apoptosis" not in names(second)
    assert "Apoptosis" in names(first)


def test_known_drugs_change_keeps_opentargets_extraction(world):
    # known_drugs never reaches _format_opentargets_text, so it must not change
    # that extraction's llm_request_hash.
    world.run()
    world.data["opentargets"]["known_drugs"] = [{"id": "D1", "name": "x"}]
    world.reset_counts()
    result, _ = world.run(force_refetch_sources=True)
    assert world.llm["opentargets"] == 0
    assert result["known_drugs"] == [{"id": "D1", "name": "x"}]


def test_one_source_config_change_leaves_other_snapshots(world):
    world.run()
    world.reset_counts()
    world.run(string_min_score=400)
    assert world.fetches["string"] == 1
    assert world.fetches["pubmed"] == world.fetches["uniprot"] == 0


# --- FORCE flags ---

def test_force_remerge_reruns_merge_only(world):
    world.run()
    world.reset_counts()
    world.run(force_remerge=True)
    assert world.llm == {"pubmed": 0, "uniprot": 0, "opentargets": 0, "merge": 1}
    assert sum(world.fetches.values()) == 0


def test_force_rerun_bypasses_every_layer(world):
    world.run()
    world.reset_counts()
    world.run(force_rerun=True)
    assert world.llm == {"pubmed": 1, "uniprot": 1, "opentargets": 1, "merge": 1}
    assert world.fetches["pubmed"] == 1


def test_cache_disabled_writes_nothing(world):
    world.run(enable_cache=False)
    assert not (world.tmp / "cache").exists()


# --- failures and refusals ---

def test_failed_gtex_is_not_cached(world):
    world.gtex_status = "failed"
    world.run()
    world.gtex_status = "ok"
    world.reset_counts()
    result, _ = world.run()
    assert "_from_cache" not in result          # re-assembled, not frozen…
    assert sum(world.llm.values()) == 0          # …from cached evidence
    assert result["evidence_status"]["gtex"] == "ok"


def test_refusal_marks_source_and_gene_continues(world):
    world.responses["pubmed"] = llm.RefusalError("extract", "bio", "declined")
    result, _ = world.run()
    assert result["evidence_status"]["pubmed"] == "refused"
    attempts = (world.tmp / "cache" / "attempts.jsonl").read_text().splitlines()
    assert [json.loads(a)["outcome"] for a in attempts].count("refused") == 1


def test_refusal_stops_after_max_attempts(world):
    world.responses["pubmed"] = llm.RefusalError("extract", "bio", "declined")
    world.run(refusal_max_attempts=2)
    world.run(refusal_max_attempts=2)
    world.reset_counts()
    result, _ = world.run(refusal_max_attempts=2)
    assert world.llm["pubmed"] == 0              # not sent a third time
    assert result["evidence_status"]["pubmed"] == "refused"


# --- run-local evidence and pruning ---

def test_cached_run_evidence_survives_shared_cache_deletion(world):
    import shutil

    world.run()
    world.run()  # assembly hit — must still copy evidence into the run dir
    shutil.rmtree(world.tmp / "cache")
    evidence = json.loads((world.tmp / "run" / "raw" / "TP53_raw.json").read_text())
    assert evidence["from_cache"] is True
    assert evidence["sources"]["uniprot"]["data"]["accession"] == "P04637"
    assert any(r["result"]["functions"] == ["merge"] for r in evidence["llm"])


def test_prune_is_age_based_across_layers(world, monkeypatch):
    world.run()
    root = world.tmp / "cache"
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=400)).isoformat()
    for layer in ("extract", "final", "sources/uniprot"):
        for path in (root / layer).glob("*.json"):
            record = read_json(path)
            record["stored_at"] = old
            atomic_write_json(path, record)
    pruned = pipeline.prune_cache(world.config(cache_max_age_days=90))
    assert pruned == 3 + 1 + 1     # 3 extractions, 1 assembly, 1 uniprot snapshot
    assert list((root / "sources" / "pubmed").glob("*.json"))
    assert list((root / "merge").glob("*.json"))


def test_prune_noop_when_disabled(world):
    world.run()
    assert pipeline.prune_cache(world.config(prune_cache=False)) == 0


# --- store primitives ---

def test_frozen_layer_never_expires_and_ttl_layer_does(tmp_path):
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1000)).isoformat()
    assert CacheLayer(tmp_path, "x", None).is_fresh({"stored_at": old})
    assert not CacheLayer(tmp_path, "x", 30).is_fresh({"stored_at": old})


def test_corrupt_cache_file_is_a_miss(tmp_path):
    layer = CacheLayer(tmp_path, "extract")
    layer.dir.mkdir(parents=True)
    layer.path("TP53", "k").write_text("{not json")
    assert layer.read("TP53", "k") is None


def _panel(genes):
    entrez = {"TP53": 7157, "MYCN": 4613, "ALK": 238}
    data = {"study": "s", "profiles": [{"id": "s_mut", "type": "MUTATION_EXTENDED"}],
            "samples": [{"sampleId": f"x{i}", "patientId": f"x{i}"} for i in range(4)],
            "genes": {g: entrez[g] for g in genes},
            "alteration_types": ["MUTATION_EXTENDED"],
            "profiled": {"MUTATION_EXTENDED": {str(entrez[g]): ["x0", "x1", "x2", "x3"]
                                               for g in genes}},
            "altered": {"MUTATION_EXTENDED": {str(entrez[g]): ["x0"] for g in genes}},
            "tmb": {}}
    return {"data": data, "status": "ok"}


def test_adding_a_gene_to_the_cbioportal_panel_keeps_other_assemblies(world):
    def run(panel):
        cfg = world.config(enable_cbioportal=True, cbioportal_study="s")
        return asyncio.run(pipeline.run_gene("TP53", cfg, pipeline.RunStats(),
                                             pipeline.RunContext(panel=panel)))
    first = run(_panel(["TP53", "MYCN"]))
    assert first["cbioportal"]["status"] == "ok"
    assert first["cbioportal"]["data"]["frequency"] == 0.25
    second = run(_panel(["TP53", "MYCN", "ALK"]))
    assert second["_from_cache"] is True


def test_failed_cbioportal_panel_is_not_cached(world):
    cfg = world.config(enable_cbioportal=True, cbioportal_study="s")
    ctx = pipeline.RunContext(panel_error="timeout")
    first = asyncio.run(pipeline.run_gene("TP53", cfg, pipeline.RunStats(), ctx))
    assert first["evidence_status"]["cbioportal"] == "failed"
    again = asyncio.run(pipeline.run_gene("TP53", cfg, pipeline.RunStats(), ctx))
    assert "_from_cache" not in again


def test_adaptive_loop_off_adds_nothing_and_on_never_touches_scored_fields(world):
    from src.orchestrator import SCORED_FIELDS

    off, _ = world.run()
    assert "report_supplement" not in off
    on, _ = world.run(enable_adaptive_loop=True, adaptive_policy="rules",
                      force_remerge=True)
    assert on["report_supplement"]["outcome"] == "completed"
    assert {k: on.get(k) for k in SCORED_FIELDS} == {k: off.get(k) for k in SCORED_FIELDS}


def test_main_end_to_end_on_fakes(world, monkeypatch, tmp_path):
    """pipeline.main() with every network/LLM touchpoint faked: outputs written,
    scoring profiles compared, and a warm second run is fully cached."""
    from unittest.mock import AsyncMock, Mock

    genes = tmp_path / "genes.txt"
    genes.write_text("TP53\nMYCN\n")
    cfg = world.config(gene_list=str(genes), compare_scoring_profiles=
                       "baseline_v1,experimental_v2", auto_update_synonyms=False)
    monkeypatch.setattr(pipeline, "config", cfg)
    for name in ("ensure_disease_terms", "ensure_census_tissue", "ensure_gene_aliases"):
        monkeypatch.setattr(pipeline, name, AsyncMock())
    monkeypatch.setattr(pipeline, "subprocess", Mock())
    monkeypatch.setattr(pipeline, "_update_latest_pointer", lambda run_dir: None)
    monkeypatch.setattr(pipeline, "setup_logging", lambda *a, **k: None)

    asyncio.run(pipeline.main())
    run = tmp_path / "run"
    final = json.loads((run / "final_annotations.json").read_text())
    assert set(final) == {"TP53", "MYCN"}
    assert (run / "prioritized_targets.tsv").read_text().startswith("gene\t")
    assert "experimental_v2_rank" in (run / "profile_comparison.tsv").read_text()
    assert (run / "raw" / "MYCN_raw.json").exists()

    world.reset_counts()
    asyncio.run(pipeline.main())
    assert sum(world.llm.values()) == 0 and sum(world.fetches.values()) == 0


def test_panel_missing_a_validated_gene_is_a_transient_failure(world):
    # Panel built while TP53's identity check was failing (e.g. NCBI 429):
    # "unavailable" would be wrong and would be cached with the assembly.
    world.data["identity"]["xrefs"] = {"entrez_id": {"value": "7157", "status": "ok"}}
    cfg = world.config(enable_cbioportal=True, cbioportal_study="s")
    ctx = pipeline.RunContext(panel=_panel(["MYCN"]))
    first = asyncio.run(pipeline.run_gene("TP53", cfg, pipeline.RunStats(), ctx))
    assert first["evidence_status"]["cbioportal"] == "failed"
    assert "Entrez" in first["cbioportal"]["reason"]
    again = asyncio.run(pipeline.run_gene("TP53", cfg, pipeline.RunStats(), ctx))
    assert again.get("_from_cache") is not True

"""Phase 4A offline experiment: deterministic claim provenance for the RMS and NBL pilot runs.

    python docs/experiments/2026-12-phase4a/run_phase4a.py        (repo root, bio_annot env)

Offline and free:
- No model call: ``src.llm._call_with_fallback`` raises.
- No network: socket connect raises.
- No ``.env``: ``load_dotenv`` is neutralized, and each worker gets only its run's
  recorded settings (``run_config.json``).

Each run's ``final_annotations.json`` and ``raw/`` are copied into a temporary
workspace, so the historical run directories are never written. ``outputs/`` is
fingerprinted before and after.

Per run, a worker builds the claim layer cold, then again warm (cache replay), and
checks invariance:
- records byte-identical
- ``SCORED_FIELDS`` content hash
- decision keys (``manifest_key``, ``render_state``, action menu)
- the recomputed ranking against the run's own ``prioritized_targets.tsv``

The parent writes:
- ``claims_<run>.json``: the layer as built
- ``results.json``: every table in ``results.md``
- ``claim_inventory.csv``: the Phase 5b labelling sheet
- ``precision_sample.csv``: 20 deterministic matches, seed 4, unreviewed
"""

from __future__ import annotations

import collections
import copy
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNS = {"RMS": "20261206_live_s55_gate045", "NBL": "20261207_phase1_C"}
SKIP_ENV = {"run_dir", "gene_list", "cache_dir"}
SEED = 4


# ── worker (one subprocess per run, its own recorded settings) ───────────────

def worker(run_id: str, workspace: str, out_path: str) -> None:
    import asyncio
    import socket

    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False

    def _no_net(*a, **k):
        raise RuntimeError("network blocked (Phase 4A is offline)")
    socket.socket.connect = _no_net
    socket.create_connection = _no_net

    sys.path.insert(0, str(REPO))
    from src import llm

    async def _no_model(*a, **k):
        raise RuntimeError("model call blocked (Phase 4A is deterministic)")
    llm._call_with_fallback = _no_model

    import pipeline
    from src.cache.hashing import content_hash
    from src.cache.layers import CachePolicy
    from src.network import build_target_network, save_prioritized_tsv
    from src import scoring
    from src.orchestrator import (SCORED_FIELDS, GeneInvestigation, available_actions,
                                  manifest_key, render_state)

    cfg = pipeline.config
    run_dir = Path(workspace) / "runs" / run_id
    policy = CachePolicy(root=Path(workspace) / "cache")
    final_bytes = (run_dir / "final_annotations.json").read_bytes()
    records = json.loads(final_bytes)

    def decision_keys(recs):
        out = {}
        for gene, rec in recs.items():
            rec = copy.deepcopy(rec)
            offered = available_actions(cfg, rec)
            out[gene] = [manifest_key(gene, rec), [(a.name, a.param) for a in offered],
                         render_state(GeneInvestigation(gene, rec, {}), offered)]
        return out

    keys_before = decision_keys(records)
    records = copy.deepcopy(records)
    scored_before = {g: content_hash({f: r.get(f) for f in SCORED_FIELDS})
                     for g, r in records.items()}

    cold = asyncio.run(pipeline.run_claim_stage(run_dir, cfg, policy))
    artifact_cold = (run_dir / "claim_provenance.json").read_bytes()
    warm = asyncio.run(pipeline.run_claim_stage(run_dir, cfg, policy))
    artifact_warm = (run_dir / "claim_provenance.json").read_bytes()

    records_after = json.loads((run_dir / "final_annotations.json").read_bytes())
    original_tsv = REPO / "outputs" / "runs" / run_id / "prioritized_targets.tsv"
    tsv = run_dir / "recomputed_prioritized_targets.tsv"
    save_prioritized_tsv(scoring.score(build_target_network(records_after),
                                       cfg.disease_context), str(tsv))
    tsv_before = run_dir / "recomputed_before_prioritized_targets.tsv"
    save_prioritized_tsv(scoring.score(build_target_network(records),
                                       cfg.disease_context), str(tsv_before))
    import pandas as pd
    ours = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    theirs = pd.read_csv(original_tsv, sep="\t", dtype=str, keep_default_na=False)
    differing = [c for c in theirs.columns if c not in ours or not ours[c].equals(theirs[c])]

    result = {
        "run_id": run_id, "cold": cold, "warm": warm,
        "warm_artifact_identical": artifact_cold == artifact_warm,
        "records_byte_identical": (run_dir / "final_annotations.json").read_bytes() == final_bytes,
        "scored_fields_hash_identical": scored_before == {
            g: content_hash({f: r.get(f) for f in SCORED_FIELDS}) for g, r in records_after.items()},
        "decision_keys_identical": keys_before == decision_keys(records_after),
        "ranking_identical_before_after_claim_stage": tsv.read_bytes() == tsv_before.read_bytes(),
        "ranking_recomputed_equals_run_tsv": tsv.read_bytes() == original_tsv.read_bytes(),
        "recomputed_vs_run_tsv": {
            "gene_order_equal": list(ours["gene"]) == list(theirs["gene"]),
            "composite_equal": ours["composite"].equals(theirs["composite"]),
            "differing_columns": differing,
            "note": "outside the pipeline the worker replays DISEASE_TERMS from run_config; "
                    "the claim stage's own invariance is the before/after comparison"},
        "tsv_sha256": {"run": hashlib.sha256(original_tsv.read_bytes()).hexdigest(),
                       "recomputed": hashlib.sha256(tsv.read_bytes()).hexdigest()},
        "claims_cache_files": sorted(p.name for p in (Path(workspace) / "cache" / "claims").glob("*.json")),
        "other_cache_layers_written": sorted(
            str(p.relative_to(Path(workspace) / "cache")) for p in
            (Path(workspace) / "cache").rglob("*") if p.is_file()
            and p.relative_to(Path(workspace) / "cache").parts[0] != "claims"),
    }
    Path(out_path).write_text(json.dumps(result, indent=1))
    shutil.copy(run_dir / "claim_provenance.json", HERE / f"claims_{run_id}.json")


# ── parent ───────────────────────────────────────────────────────────────────

def fingerprint(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file() and not p.is_symlink()}


def run_env(run_id: str, workspace: Path) -> dict:
    sys.path.insert(0, str(REPO))
    from webapp.schema import FIELDS_BY_NAME, to_env_value
    cfg = json.loads((REPO / "outputs" / "runs" / run_id / "run_config.json").read_text())["config"]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(workspace),
           "PYTHONDONTWRITEBYTECODE": "1", "CACHE_DIR": str(workspace / "cache"),
           "RUN_DIR": str(workspace / "runs" / run_id)}
    for name, value in cfg.items():
        if name in FIELDS_BY_NAME and name not in SKIP_ENV and value is not None:
            env[FIELDS_BY_NAME[name].env] = to_env_value(FIELDS_BY_NAME[name], value)
    return env


def run_worker(run_id: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        src = REPO / "outputs" / "runs" / run_id
        dst = ws / "runs" / run_id
        dst.mkdir(parents=True)
        shutil.copy(src / "final_annotations.json", dst)
        shutil.copytree(src / "raw", dst / "raw")
        out = ws / "worker.json"
        proc = subprocess.run([sys.executable, __file__, "--worker", run_id, str(ws), str(out)],
                              cwd=REPO, env=run_env(run_id, ws), capture_output=True, text=True)
        if proc.returncode:
            sys.stderr.write(proc.stderr[-4000:])
            raise SystemExit(f"worker for {run_id} failed")
        return json.loads(out.read_text())


def norm(t):
    sys.path.insert(0, str(REPO))
    from src.claims import normalize
    return normalize(t)


def feasibility(run_id: str, layer: dict, final: dict) -> dict:
    """The design note's three figures, recomputed on raw items (before dedup)."""
    from src.claims import _extraction_items, find_elided_quote, find_phrase
    out = collections.Counter()
    for gene, g in layer["genes"].items():
        ext = {s: None for s in g["extraction_lineage"]}
        out["extractions_mapped"] += len(ext)
        out["extractions_unmapped"] += len(g["source_material"]["unmapped_extractions"])
        raw = json.loads((REPO / "outputs/runs" / run_id / "raw" / f"{gene}_raw.json").read_text())
        results = {}
        from_hash = {r["llm_request_hash"]: r["result"] for r in raw["llm"]}
        for s, e in g["extraction_lineage"].items():
            results[s] = from_hash[e["request_hash"]]
        rec = final[gene]
        for f in ("functions", "cellular_states", "disease_associations", "interactors"):
            for item in rec.get(f) or []:
                text = item["disease"] if f == "disease_associations" else str(item)
                if f == "cellular_states" and text.startswith("CellxGene: "):
                    continue
                out["list_claims"] += 1
                if any(norm(text) in {norm(x) for x in _extraction_items(r, f)}
                       for r in results.values()):
                    out["list_claims_matched"] += 1
        abstracts = [a.get("abstract") or "" for a in
                     (raw["sources"]["pubmed"]["data"] or {}).get("abstracts", [])]
        for d in rec.get("pathway_details") or []:
            q = d.get("supporting_evidence") or ""
            if q:
                out["pathway_quotes"] += 1
                n = sum(1 for a in abstracts if find_phrase(q, a, 0))
                out["pathway_quotes_found"] += n >= 1
                out["pathway_quotes_unique"] += n == 1
                if not n:
                    out["pathway_quotes_elided_found"] += any(find_elided_quote(q, a) for a in abstracts)
    return dict(out)


def main() -> None:
    sys.path.insert(0, str(REPO))
    before = fingerprint(REPO / "outputs")
    workers, layers, finals = {}, {}, {}
    for panel, run_id in RUNS.items():
        workers[panel] = run_worker(run_id)
        layers[panel] = json.loads((HERE / f"claims_{run_id}.json").read_text())
        finals[panel] = json.loads((REPO / "outputs/runs" / run_id /
                                    "final_annotations.json").read_text())
    after = fingerprint(REPO / "outputs")

    per_gene, per_field = {}, collections.defaultdict(collections.Counter)
    inventory, matches = [], []
    for panel, layer in layers.items():
        run_id = RUNS[panel]
        for gene, g in layer["genes"].items():
            c = collections.Counter()
            for cl in g["claims"]:
                f = cl["field"]
                lin, att = cl["lineage"]["status"], cl["attribution"]["status"]
                lit = cl["attribution"]["candidate_ids_by_kind"].get("literature", [])
                for bucket in (c, per_field[f]):
                    bucket["claims"] += 1
                    bucket["items"] += len(cl["field_paths"])
                    bucket[f"lineage:{lin}"] += 1
                    bucket["lineage_recovered"] += lin in ("extraction_exact", "assembly")
                    bucket[f"attribution:{att}"] += 1
                    bucket["literature_unique"] += len(lit) == 1
                    bucket["literature_ambiguous"] += len(lit) > 1
                    bucket["rejected_ids"] += len(cl["rejected_source_ids"])
                    for s in cl["candidate_sources"]:
                        bucket[f"method:{s['method']}"] += 1
                    bucket["needs_model"] += att in ("lineage_only", "unresolved", "no_source_text") \
                        or lin == "not_in_any_extraction"
                inventory.append({
                    "claim_id": cl["claim_id"], "run_id": run_id, "gene": gene, "field": f,
                    "claim_text": cl["text"], "lineage_status": lin, "attribution_status": att,
                    "candidate_source_ids": ";".join(
                        sid for ids in cl["attribution"]["candidate_ids_by_kind"].values()
                        for sid in ids),
                    "label": ""})
                for s in cl["candidate_sources"]:
                    if s["evidence_tier"] == "extraction_input" and s["method"] in (
                            "phrase_match", "quote_match", "quote_match_elided"):
                        matches.append({"run_id": run_id, "gene": gene, "claim_id": cl["claim_id"],
                                        "field": f, "claim_text": cl["text"],
                                        "matched_on": (cl["attributes"].get("supporting_evidence")
                                                       if s["method"].startswith("quote_match") else
                                                       cl["attributes"].get("disease") or cl["text"]),
                                        "method": s["method"], "source_id": s["source_id"],
                                        "source_excerpt": s["excerpt"],
                                        "review_status": "unreviewed", "precise": "", "notes": ""})
            sm = g["source_material"]["pubmed"]
            c["pubmed_shown"] = sm["shown_to_extractor"]
            c["pubmed_empty_abstracts"] = len(sm["shown_with_empty_abstract"])
            c["pubmed_cited_without_record"] = len(sm["cited_without_abstract_record"])
            per_gene[f"{panel}/{gene}"] = dict(c)

    sample = random.Random(SEED).sample(matches, 20)
    with open(HERE / "precision_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0]))
        w.writeheader()
        w.writerows(sample)
    with open(HERE / "claim_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inventory[0]))
        w.writeheader()
        w.writerows(inventory)

    results = {
        "runs": RUNS, "workers": workers,
        "outputs_unchanged": before == after, "outputs_files_checked": len(before),
        "feasibility_reproduction": {p: feasibility(RUNS[p], layers[p], finals[p]) for p in RUNS},
        "per_gene": per_gene, "per_field": {k: dict(v) for k, v in per_field.items()},
        "deterministic_matches_total": len(matches), "sample_seed": SEED,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: results[k] for k in ("outputs_unchanged", "feasibility_reproduction")},
                     indent=1))
    for p, w in workers.items():
        print(p, {k: w[k] for k in w if k not in ("claims_cache_files", "tsv_sha256")})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:5])
    else:
        main()

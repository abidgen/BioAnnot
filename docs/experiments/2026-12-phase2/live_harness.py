"""Phase 2 final validation harness — S1 (live), S2 (warm replay), S3 (disabled).

Invokes the real report stage (``pipeline.run_report_stage``) for the seven
validation genes with only the surface source enabled. Not the annotation
pipeline: no extraction, merge, scoring run or report run of pipeline.py.

Guarantees, enforced here rather than assumed:
* ``.env`` is never read (``dotenv.load_dotenv`` is neutralized before import,
  exactly as tests/conftest.py does); no credential is set or printed.
* Zero LLM calls: ``src.llm._call_api`` is replaced by a function that raises,
  and every call reaching the cost boundary (``usage_sink``) is counted.
* Each source fetch and the CSPA file download is counted at its function.

Usage (repo root):  python docs/experiments/2026-12-phase2/live_harness.py CACHE_DIR OUT_DIR
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import sys
from pathlib import Path

import dotenv

dotenv.load_dotenv = lambda *a, **k: False  # never read .env

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pipeline  # noqa: E402
from src import llm, network  # noqa: E402
from src.cache.layers import CachePolicy  # noqa: E402
from src.config import PipelineConfig  # noqa: E402
from src.fetchers import surface as sf  # noqa: E402
from src.gene_identity import related_antigens  # noqa: E402
from src.orchestrator import SCORED_FIELDS  # noqa: E402
from src.redact import RedactingFormatter, count_secrets  # noqa: E402

GENES = ("CD276", "GPC2", "FGFR4", "MYCN", "B4GALNT1", "TNFRSF17", "GPRC5D")
# Step 1 live lookups (UniProt REST + HPA), used only where no cached identity exists.
STEP1_IDS = {"TNFRSF17": ("Q02223", "ENSG00000048462"),
             "GPRC5D": ("Q9NZD1", "ENSG00000111291")}
IDENTITY_CACHE = REPO / "outputs" / "cache" / "sources" / "identity"

COUNTS: dict[str, int] = {}
LLM_CALLS: list = []


def _count(name, fn):
    async def wrapped(*a, **k):
        COUNTS[name] = COUNTS.get(name, 0) + 1
        return await fn(*a, **k)
    return wrapped


def _no_llm(*a, **k):
    raise RuntimeError("LLM call attempted in the surface harness")


def install_counters():
    pipeline.fetch_uniprot_topology = _count("uniprot_topology", sf.fetch_uniprot_topology)
    pipeline.fetch_hpa = _count("hpa", sf.fetch_hpa)
    pipeline.fetch_cspa = _count("cspa_lookup", sf.fetch_cspa)
    sf._download_cspa = _count("cspa_file_download", sf._download_cspa)
    llm._call_api = _no_llm


def identity_for(gene: str) -> tuple[dict, str]:
    hits = sorted(IDENTITY_CACHE.glob(f"{gene}_*.json"))
    if hits:
        rec = json.loads(hits[0].read_text())
        return rec["data"], f"cached identity record {hits[0].name}"
    acc, ens = STEP1_IDS[gene]
    return ({"hgnc_symbol": gene, "related_antigens": related_antigens(gene), "xrefs": {
        "uniprot_accession": {"status": "ok", "value": acc},
        "ensembl_id": {"status": "ok", "value": ens}}},
        "harness-constructed from Step 1 live lookups (no cached identity)")


def config(cache_dir: str, enabled: bool) -> PipelineConfig:
    c = PipelineConfig()
    c.cache_dir = cache_dir
    c.enable_cache = True
    for flag in ("enable_cbioportal", "enable_depmap", "enable_chembl",
                 "enable_clinical_trials", "enable_adaptive_loop"):
        setattr(c, flag, False)
    c.enable_surface_evidence = enabled
    return c


async def stage(gene: str, cfg: PipelineConfig, record: dict | None = None):
    identity, origin = identity_for(gene)
    record = record if record is not None else {"modality": {"modality_class": "unknown"}}
    with llm.usage_sink(LLM_CALLS.append):
        used = await pipeline.run_report_stage(
            gene, record, cfg, CachePolicy.from_config(cfg), identity, pipeline.RunContext())
    return record, used, identity, origin


def snap_summary(used: dict) -> dict:
    return {s: {"status": v["status"], "cache_hit": v["cache_hit"],
                "fetched_at": v.get("fetched_at"), "content_hash": v["source_content_hash"]}
            for s, v in used.items()}


def live_checks(gene: str, identity: dict, used: dict) -> dict:
    """Does each live response belong to the gene asked for?"""
    up = (used.get("surface_uniprot") or {}).get("data") or {}
    hpa = (used.get("surface_hpa") or {}).get("data") or {}
    acc = identity["xrefs"]["uniprot_accession"]["value"]
    ens = identity["xrefs"]["ensembl_id"]["value"]
    return {"uniprot_accession_matches": up.get("accession") == acc if up else None,
            "uniprot_release": up.get("release"),
            "hpa_ensembl_matches": hpa.get("ensembl_id") == ens if hpa else None,
            "hpa_version": hpa.get("version"), "hpa_url": hpa.get("url")}


def score_tsv(annotations: dict, panel: Path, out: Path) -> bytes:
    ctx = json.loads((panel / "disease_context.json").read_text())
    ctx["scoring_terms"] = set(ctx["scoring_terms"])
    network.load_disease_context = lambda: ctx
    scores = network.compute_priority_scores(network.build_target_network(annotations),
                                             ctx["context"])
    network.save_prioritized_tsv(scores, str(out))
    return out.read_bytes()


async def main(cache_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "harness.log", mode="w", encoding="utf-8")
    handler.setFormatter(RedactingFormatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    install_counters()
    result: dict = {"genes": GENES, "cache_dir_fresh": not Path(cache_dir).exists()}
    cspa_existed = sf.CSPA_FILE.exists()

    # S1 — live, fresh cache.
    on = config(cache_dir, True)
    s1 = {}
    for gene in GENES:
        try:
            record, used, identity, origin = await stage(gene, on)
            s1[gene] = {"identity_origin": origin, "snapshots": snap_summary(used),
                        "live_checks": live_checks(gene, identity, used),
                        "surface_evidence": record["surface_evidence"],
                        "evidence_status_written": "evidence_status" in record}
        except Exception as exc:  # report the actual outcome; never substitute fixtures
            s1[gene] = {"error": f"{type(exc).__name__}: {exc}"}
    result["S1_counts"] = dict(COUNTS)
    result["cspa_file"] = {"existed_before": cspa_existed, "path": str(sf.CSPA_FILE),
                           "sha256": sf.sha256_file(sf.CSPA_FILE) if sf.CSPA_FILE.exists()
                           else None, "pinned": sf.CSPA_SHA256,
                           "size": sf.CSPA_FILE.stat().st_size if sf.CSPA_FILE.exists() else None}
    result["cspa_file"]["matches_pin"] = result["cspa_file"]["sha256"] == sf.CSPA_SHA256

    # S2 — warm replay against the same cache.
    COUNTS.clear()
    s2 = {}
    for gene in GENES:
        record, used, _, _ = await stage(gene, on)
        s2[gene] = {"snapshots": snap_summary(used), "surface_evidence": record["surface_evidence"]}
    result["S2_counts"] = dict(COUNTS)
    result["S2_identical"] = {g: json.dumps(s2[g]["surface_evidence"], sort_keys=True)
                              == json.dumps(s1[g].get("surface_evidence"), sort_keys=True)
                              for g in GENES}
    result["S2_all_cache_hits"] = {g: all(v["cache_hit"] for v in s2[g]["snapshots"].values())
                                   for g in GENES}

    # S3 — feature disabled: no retrieval; existing annotations and scores unchanged.
    COUNTS.clear()
    off = config(cache_dir, False)
    s3: dict = {}
    for panel in ("nb", "rms"):
        d = REPO / "tests" / "fixtures" / "baseline_v1" / panel
        ann = json.loads((d / "final_annotations.json").read_text())
        frozen = (d / "prioritized_targets.tsv").read_bytes()
        unchanged = {}
        for gene, rec in ann.items():
            rec.setdefault("modality", {"modality_class": "unknown"})  # stage precondition
            before = json.dumps(rec, sort_keys=True)
            await stage(gene, off, rec) if gene in GENES else None
            unchanged[gene] = json.dumps(rec, sort_keys=True) == before
        for rec in ann.values():
            rec.pop("modality", None)
        tsv_off = score_tsv(ann, d, out / f"{panel}_off.tsv")
        # Same annotations with the S1 surface evidence attached (feature-on output).
        rich = copy.deepcopy(ann)
        attached = [g for g in rich if g in s1 and "surface_evidence" in s1[g]]
        for g in attached:
            rich[g]["surface_evidence"] = s1[g]["surface_evidence"]
        tsv_on = score_tsv(rich, d, out / f"{panel}_with_surface.tsv")
        scored_same = all(json.dumps({k: ann[g].get(k) for k in SCORED_FIELDS}, sort_keys=True)
                          == json.dumps({k: rich[g].get(k) for k in SCORED_FIELDS},
                                        sort_keys=True) for g in ann)
        s3[panel] = {"genes": sorted(ann), "surface_attached_to": attached,
                     "records_unchanged_by_disabled_stage": unchanged,
                     "tsv_disabled_equals_frozen_baseline": tsv_off == frozen,
                     "tsv_with_surface_equals_frozen_baseline": tsv_on == frozen,
                     "tsv_sha256": hashlib.sha256(tsv_on).hexdigest(),
                     "scored_fields_identical": scored_same}
        # Report generation from the surface-attached panel.
        run = out / f"report_{panel}"
        run.mkdir(exist_ok=True)
        (run / "final_annotations.json").write_text(json.dumps(rich))
        (run / "prioritized_targets.tsv").write_bytes(tsv_on)
        from scripts.generate_report import generate_report
        html = generate_report(run).read_text()
        s3[panel]["report"] = {"bytes": len(html), "surface_sections": html.count(
            "<h3>Surface evidence</h3>"), "status_meaning_note": "not whether the protein is"
            in html, "llm_free": True}
    result["S3_counts"] = dict(COUNTS)
    result["S3"] = s3

    result["llm_calls"] = len(LLM_CALLS)
    log_text = (out / "harness.log").read_text()
    result["log"] = {"lines": log_text.count("\n"), "secrets_found": count_secrets(log_text),
                     "mentions_api_key_param": "api_key=" in log_text}
    (out / "s1_surface_evidence.json").write_text(json.dumps(s1, indent=1, sort_keys=True))
    (out / "results.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "S3"}, indent=1, default=str))
    print(json.dumps(s3, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))

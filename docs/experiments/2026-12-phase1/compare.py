"""Canonical scientific comparison of runs A, B, C (V2 Phase 1B). No network, no LLM.

    python docs/experiments/2026-12-phase1/compare.py OUT_JSON

Canonical content = each gene's record from final_annotations.json with
report_supplement removed (B/C only, report-only by design) and every
timestamp or run-metadata key removed (any key ending in ``_at``, plus
``run_dir``), and the ranked table prioritized_targets.tsv. Scored fields
(src/orchestrator.py:SCORED_FIELDS) are also compared on their own.

Caveat recorded in the output: A, B and C share one cache, so their
equality shows the adaptive loop writes no scored field. It does not measure
fresh-run (cold) variability.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.orchestrator import SCORED_FIELDS  # noqa: E402

RUNS = {k: ROOT / "outputs" / "runs" / f"20261207_phase1_{k}" for k in ("A", "B", "C")}
META_KEYS = {"run_dir"}


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items())
                if not k.endswith("_at") and k not in META_KEYS}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    return value


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load(run: Path) -> dict:
    ann = json.loads((run / "final_annotations.json").read_text(encoding="utf-8"))
    supplements = {g: r.pop("report_supplement", None) for g, r in ann.items()}
    records = {g: canonical(r) for g, r in ann.items()}
    scored = {g: canonical({k: r.get(k) for k in SCORED_FIELDS}) for g, r in ann.items()}
    tsv = pd.read_csv(run / "prioritized_targets.tsv", sep="\t")
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    return {"records": records, "scored": scored, "supplements": supplements, "tsv": tsv,
            "config": cfg}


def main(out: Path) -> None:
    data = {k: load(p) for k, p in RUNS.items()}
    genes = sorted(data["A"]["records"])
    result = {"genes": genes, "caveat": (
        "A, B and C share one cache: equality shows the adaptive loop writes no scored "
        "field; it does not measure fresh-run variability.")}
    for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
        x, y = data[a], data[b]
        result[f"{a}_vs_{b}"] = {
            "canonical_records_equal": x["records"] == y["records"],
            "scored_fields_equal": x["scored"] == y["scored"],
            "ranked_table_equal": x["tsv"].equals(y["tsv"]),
            "per_gene_record_digest_equal": {
                g: digest(x["records"][g]) == digest(y["records"][g]) for g in genes},
        }
    result["B_vs_C_supplements_equal"] = data["B"]["supplements"] == data["C"]["supplements"]
    result["ranking"] = {k: list(zip(d["tsv"]["gene"], d["tsv"]["composite"].round(4)))
                         for k, d in data.items()}
    result["record_digests"] = {k: {g: digest(d["records"][g]) for g in genes}
                                for k, d in data.items()}
    result["evidence_status"] = {g: data["A"]["records"][g].get("evidence_status")
                                 for g in genes}
    out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("record_digests", "evidence_status")}, indent=1, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

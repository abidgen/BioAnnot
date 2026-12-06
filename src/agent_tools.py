"""Tools for the conversational interface (plan Step 7).

One registry: each :class:`Tool` has a strict JSON schema, a handler, and a
``read_only`` flag. Read-only tools answer questions from finished runs on
disk (reusing ``webapp.runs``); the single mutating tool,
``run_pipeline_for_genes``, reuses ``webapp.runner``'s validated subprocess
spawn and only runs after the caller's ``confirm`` callback says yes.

Schemas are ``strict``: every property is required (optional ones are
nullable) and every object closes ``additionalProperties`` — what strict tool
use requires.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from webapp import runs as runs_mod

RANKING_COLUMNS = ["gene", "composite", "disease_score", "druggability_score",
                   "cellxgene_score", "confidence", "safety_penalty", "safety_flag"]
RECORD_FIELDS = ["functions", "pathways", "disease_associations", "interactors",
                 "druggability_notes", "tractability", "known_drugs", "confidence",
                 "source_count", "evidence_status", "modality", "safety_assessment",
                 "cbioportal", "depmap", "chembl", "clinical_trials", "report_supplement"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    handler: Callable[..., Any]
    read_only: bool = True

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "strict": True,
                "input_schema": {"type": "object", "properties": self.properties,
                                 "required": list(self.properties),
                                 "additionalProperties": False}}


def _nullable(t: str, description: str) -> dict:
    return {"type": [t, "null"], "description": description}


# ── run-dir helpers ──────────────────────────────────────────────────────────

def _run_dir(run_id: str | None) -> Path:
    if run_id:
        path = runs_mod.run_dir_for(run_id)
        if path is None:
            raise ValueError(f"Unknown run {run_id!r}")
        return path
    latest = runs_mod.list_runs(limit=1)
    if not latest:
        raise ValueError("No runs found")
    return runs_mod.RUNS_ROOT / latest[0]["run_id"]


def _annotations(run_dir: Path) -> dict:
    path = run_dir / "final_annotations.json"
    if not path.exists():
        raise ValueError(f"Run {run_dir.name} has no final_annotations.json")
    return json.loads(path.read_text(encoding="utf-8"))


# ── handlers ─────────────────────────────────────────────────────────────────

def list_runs(limit: int | None = None) -> list[dict]:
    keep = ("run_id", "started", "status", "disease_context", "genes", "has_report")
    return [{k: r[k] for k in keep} for r in runs_mod.list_runs(limit=limit or 10)]


def get_gene_annotation(gene: str, run_id: str | None = None) -> dict:
    run_dir = _run_dir(run_id)
    record = _annotations(run_dir).get(gene.upper())
    if record is None:
        raise ValueError(f"{gene} is not in run {run_dir.name}")
    return {"run_id": run_dir.name, "gene": gene.upper(),
            **{k: record[k] for k in RECORD_FIELDS if k in record}}


def get_priority_ranking(run_id: str | None = None, top_n: int | None = None) -> dict:
    run_dir = _run_dir(run_id)
    df = pd.read_csv(run_dir / "prioritized_targets.tsv", sep="\t")
    cols = [c for c in RANKING_COLUMNS if c in df.columns]
    rows = df[cols].head(top_n or 10)
    return {"run_id": run_dir.name, "rows": json.loads(rows.to_json(orient="records"))}


def explain_safety_flag(gene: str, run_id: str | None = None) -> dict:
    record = get_gene_annotation(gene, run_id)
    safety = record.get("safety_assessment") or {}
    status = (record.get("evidence_status") or {}).get("gtex", "ok")
    if status != "ok":
        why = (f"GTEx evidence is '{status}', so the safety term carries no real "
               "measurement for this gene.")
    elif safety.get("tier1_flag"):
        why = (f"Tier 1: expression above the vital-organ threshold in "
               f"{sorted(safety.get('tier1_high_tissues') or {})} → ×"
               f"{safety.get('safety_penalty')}.")
    elif safety.get("tier2_flag"):
        why = (f"Tier 2: elevated in {len(safety.get('tier2_high_tissues') or {})} secondary "
               f"tissues → ×{safety.get('safety_penalty')}.")
    else:
        why = "Not flagged: no tissue crossed its tier threshold (no penalty)."
    return {"run_id": record["run_id"], "gene": record["gene"], "gtex_status": status,
            "explanation": why, "note": safety.get("safety_note", ""),
            "max_vital_tpm": safety.get("max_vital_tpm"), "max_tpm": safety.get("max_tpm")}


def search_cached_genes(query: str) -> list[dict]:
    """Genes (prefix match) annotated in any past run, with the runs holding them."""
    q = query.upper().strip()
    hits: dict[str, list[str]] = {}
    for run in runs_mod.list_runs():
        path = runs_mod.RUNS_ROOT / run["run_id"] / "final_annotations.json"
        if not path.exists():
            continue
        for gene in json.loads(path.read_text(encoding="utf-8")):
            if gene.startswith(q):
                hits.setdefault(gene, []).append(run["run_id"])
    return [{"gene": g, "runs": r} for g, r in sorted(hits.items())]


def make_run_pipeline(confirm: Callable[[str], bool], runner=None) -> Callable[..., dict]:
    """The mutating tool, bound to a confirmation callback and a runner."""

    def run_pipeline_for_genes(genes: list[str], disease_context: str | None = None) -> dict:
        from webapp.runner import PipelineRunner, parse_gene_list, validate_overrides

        clean = parse_gene_list(",".join(genes))
        if not clean:
            raise ValueError("No valid gene symbols given")
        overrides = {"disease_context": disease_context} if disease_context else {}
        problems = validate_overrides(overrides)
        if problems:
            raise ValueError("; ".join(problems))
        summary = (f"Run the full pipeline for {', '.join(clean)}"
                   + (f" in '{disease_context}'" if disease_context else "")
                   + ". This makes paid model calls.")
        if not confirm(summary):
            return {"started": False, "reason": "The user declined."}
        state = (runner or PipelineRunner()).start(clean, overrides)
        return {"started": True, "run_id": state.run_id, "genes": clean}

    return run_pipeline_for_genes


def build_tools(confirm: Callable[[str], bool], runner=None) -> dict[str, Tool]:
    tools = [
        Tool("list_runs", "List recent pipeline runs, newest first.",
             {"limit": _nullable("integer", "How many runs (default 10).")}, list_runs),
        Tool("get_gene_annotation", "The annotation record for one gene in a run.",
             {"gene": {"type": "string", "description": "HGNC symbol"},
              "run_id": _nullable("string", "Run id; null = latest run.")},
             get_gene_annotation),
        Tool("get_priority_ranking", "The ranked target table of a run.",
             {"run_id": _nullable("string", "Run id; null = latest run."),
              "top_n": _nullable("integer", "Rows to return (default 10).")},
             get_priority_ranking),
        Tool("explain_safety_flag", "Why a gene was or wasn't given a GTEx safety penalty.",
             {"gene": {"type": "string", "description": "HGNC symbol"},
              "run_id": _nullable("string", "Run id; null = latest run.")},
             explain_safety_flag),
        Tool("search_cached_genes", "Find genes annotated in any past run (prefix match).",
             {"query": {"type": "string", "description": "Symbol or prefix"}},
             search_cached_genes),
        Tool("run_pipeline_for_genes",
             "Start a new pipeline run. Costs money; the user must confirm first.",
             {"genes": {"type": "array", "items": {"type": "string"}},
              "disease_context": _nullable("string", "Disease; null = configured default.")},
             make_run_pipeline(confirm, runner), read_only=False),
    ]
    return {t.name: t for t in tools}


def execute(tools: dict[str, Tool], name: str, args: dict) -> tuple[str, bool]:
    """Run one tool call → ``(json_text, is_error)``; errors are returned to the
    model as tool results rather than raised."""
    tool = tools.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool {name}"}), True
    try:
        return json.dumps(tool.handler(**args), default=str), False
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return json.dumps({"error": str(exc)}), True

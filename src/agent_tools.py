"""Tools for the conversational interface (plan Step 7).

One registry: each :class:`Tool` has a strict JSON schema, a handler, and a
``read_only`` flag. Read-only tools answer questions from finished runs on
disk (reusing ``webapp.runs``); the single mutating tool,
``run_pipeline_for_genes``, reuses ``webapp.runner``'s validated subprocess
spawn and only runs after the caller's ``confirm`` callback says yes.

Schemas are ``strict``: every property is required (optional ones are
nullable) and every object closes ``additionalProperties`` — what strict tool
use requires.

The read-only tools are also what the MCP server (``mcp_server.py``, V2 Phase
3A) exposes, via :func:`build_read_only_tools` — which cannot contain the
execution tool. Read-only handlers only read files under ``outputs/runs/``:
inputs are validated (run id, gene symbol, limits), every file is resolved and
must stay inside its run directory (no symlink escape) and under a size cap,
and run configuration is reduced to the declared, credential-free fields.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.cache.fields import CONFIG_FIELD_LAYERS, is_credential_name
from src.cache.hashing import content_hash
from src.orchestrator import SCORED_FIELDS
from webapp import runs as runs_mod

RANKING_COLUMNS = ["gene", "composite", "disease_score", "druggability_score",
                   "cellxgene_score", "confidence", "safety_penalty", "safety_flag"]
RECORD_FIELDS = ["functions", "pathways", "disease_associations", "interactors",
                 "druggability_notes", "tractability", "known_drugs", "confidence",
                 "source_count", "evidence_status", "modality", "safety_assessment",
                 "cbioportal", "depmap", "chembl", "clinical_trials", "report_supplement",
                 "surface_evidence"]

# Input and output bounds for the read-only tools.
GENE_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,24}$")  # HGNC symbols, upper-cased
MAX_FILE_BYTES = 64 * 1024 * 1024
LIMITS = {"limit": (10, 1, 50), "top_n": (10, 1, 100)}
MAX_SEARCH_HITS = 200
# Never returned from run configuration, even if a future field is declared.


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


# ── input validation ─────────────────────────────────────────────────────────

def _gene(gene: str) -> str:
    symbol = (gene or "").strip().upper()
    if not GENE_RE.match(symbol):
        raise ValueError("Not a valid gene symbol (letters, digits and '-', at most 25)")
    return symbol


def _bounded(name: str, value: int | None) -> int:
    default, low, high = LIMITS[name]
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


# ── run-dir helpers ──────────────────────────────────────────────────────────

def _run_dir(run_id: str | None) -> Path:
    if run_id:
        if not runs_mod.is_valid_run_id(run_id):
            raise ValueError("Not a valid run id (YYYYMMDD_HHMMSS or YYYYMMDD_name)")
        path = runs_mod.run_dir_for(run_id)
        if path is None:
            raise ValueError(f"Unknown run {run_id!r}")
        return path
    latest = runs_mod.list_runs(limit=1)
    if not latest:
        raise ValueError("No runs found")
    return _run_dir(latest[0]["run_id"])


def _run_file(run_dir: Path, name: str, required: bool = True) -> Path | None:
    """``run_dir/name`` only if it resolves inside ``run_dir`` (a symlink pointing
    elsewhere is refused), is a regular file, and is under the size cap."""
    path = (run_dir / name).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except ValueError:
        raise ValueError(f"Run {run_dir.name}: {name} resolves outside the run") from None
    if not path.is_file():
        if required:
            raise ValueError(f"Run {run_dir.name} has no {name}")
        return None
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Run {run_dir.name}: {name} exceeds the {MAX_FILE_BYTES} byte cap")
    return path


def _read_json(run_dir: Path, name: str, required: bool = True):
    path = _run_file(run_dir, name, required)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"Run {run_dir.name}: {name} is not valid JSON") from None


def _annotations(run_dir: Path) -> dict:
    return _read_json(run_dir, "final_annotations.json")


def _ranking(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(_run_file(run_dir, "prioritized_targets.tsv"), sep="\t")


def safe_config(config: dict) -> dict:
    """Only declared, cache-relevant config fields, never anything credential-like
    (``src/cache/fields.py:is_credential_name``). A ``run_config.json`` written
    before the allowlist may hold the NCBI key and email; they never leave."""
    return {k: v for k, v in sorted((config or {}).items())
            if k in CONFIG_FIELD_LAYERS and not is_credential_name(k)}


# ── handlers ─────────────────────────────────────────────────────────────────

def list_runs(limit: int | None = None) -> list[dict]:
    keep = ("run_id", "started", "status", "disease_context", "genes", "has_report")
    return [{k: r[k] for k in keep} for r in runs_mod.list_runs(limit=_bounded("limit", limit))]


def get_gene_annotation(gene: str, run_id: str | None = None) -> dict:
    symbol = _gene(gene)
    run_dir = _run_dir(run_id)
    record = _annotations(run_dir).get(symbol)
    if record is None:
        raise ValueError(f"{symbol} is not in run {run_dir.name}")
    return {"run_id": run_dir.name, "gene": symbol,
            **{k: record[k] for k in RECORD_FIELDS if k in record}}


def get_priority_ranking(run_id: str | None = None, top_n: int | None = None) -> dict:
    run_dir = _run_dir(run_id)
    df = _ranking(run_dir)
    cols = [c for c in RANKING_COLUMNS if c in df.columns]
    rows = df[cols].head(_bounded("top_n", top_n))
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
    q = _gene(query)
    hits: dict[str, list[str]] = {}
    for run in runs_mod.list_runs():
        run_dir = runs_mod.run_dir_for(run["run_id"])
        if run_dir is None:
            continue
        try:
            annotations = _read_json(run_dir, "final_annotations.json", required=False)
        except ValueError:
            continue
        for gene in annotations or {}:
            if gene.startswith(q):
                hits.setdefault(gene, []).append(run["run_id"])
    return [{"gene": g, "runs": r} for g, r in sorted(hits.items())][:MAX_SEARCH_HITS]


def get_decision_trace(gene: str, run_id: str | None = None) -> dict:
    """The bounded adaptive investigation for one gene, as the run recorded it:
    outcome, each decision (with its rationale) and each action's result."""
    record = get_gene_annotation(gene, run_id)
    sup = record.get("report_supplement")
    if not sup:
        return {"run_id": record["run_id"], "gene": record["gene"], "investigated": False,
                "note": "No adaptive investigation in this run for this gene "
                        "(ENABLE_ADAPTIVE_LOOP off, or it was skipped)."}
    return {"run_id": record["run_id"], "gene": record["gene"], "investigated": True,
            **{k: sup.get(k) for k in ("outcome", "policy", "policy_version", "loop_trace",
                                       "results", "note")}}


def _evidence_summary(run_dir: Path, gene: str) -> dict | None:
    raw = _read_json(run_dir, f"raw/{gene}_raw.json", required=False)
    if raw is None:
        return None
    sources = {
        name: {k: snap.get(k) for k in ("status", "fetched_at", "stored_at", "query_key",
                                         "source_content_hash", "cache_hit") if k in snap}
        for name, snap in sorted((raw.get("sources") or {}).items())}
    llm = [{k: r.get(k) for k in ("label", "llm_request_hash", "llm_result_hash", "usage")}
           for r in raw.get("llm") or []]
    return {"from_cache": raw.get("from_cache"), "sources": sources, "llm_calls": llm}


def get_run_provenance(run_id: str | None = None, gene: str | None = None) -> dict:
    """What a run used: when it started, its genes, prompt version, the declared
    (credential-free) configuration, and per-gene source snapshots and LLM calls
    (status, timestamps, content hashes and token usage — not the content)."""
    run_dir = _run_dir(run_id)
    cfg = _read_json(run_dir, "run_config.json", required=False)
    annotations = _read_json(run_dir, "final_annotations.json", required=False)
    genes = [_gene(gene)] if gene else sorted(annotations or {})
    out = {"run_id": run_dir.name, "has_run_config": cfg is not None,
           "started_at": (cfg or {}).get("started_at"), "genes": (cfg or {}).get("genes"),
           "prompt_version": (cfg or {}).get("prompt_version"),
           "config": safe_config((cfg or {}).get("config")),
           "evidence": {g: _evidence_summary(run_dir, g) for g in genes}}
    notes = []
    if cfg is None:
        notes.append("This run predates run_config.json; configuration is not recorded.")
    if annotations is None:
        notes.append("This run wrote no final_annotations.json (it did not finish).")
    if notes:
        out["note"] = " ".join(notes)
    return out


def compare_runs(run_a: str, run_b: str) -> dict:
    """Two runs side by side: rank and composite per gene, which scored fields
    differ per shared gene (by content hash), and which declared config differs."""
    dirs = {"a": _run_dir(run_a), "b": _run_dir(run_b)}
    rank, ann, cfg = {}, {}, {}
    for side, d in dirs.items():
        df = _ranking(d)
        rank[side] = {row["gene"]: (i + 1, row.get("composite"))
                      for i, row in enumerate(df.to_dict("records"))}
        ann[side] = _annotations(d)
        cfg[side] = safe_config((_read_json(d, "run_config.json", required=False) or {})
                                .get("config"))
    genes = sorted(set(rank["a"]) | set(rank["b"]))
    rows = []
    for g in genes:
        a, b = rank["a"].get(g), rank["b"].get(g)
        row = {"gene": g, "rank_a": a and a[0], "rank_b": b and b[0],
               "composite_a": a and a[1], "composite_b": b and b[1]}
        if a and b and a[1] is not None and b[1] is not None:
            row["composite_delta"] = round(b[1] - a[1], 6)
        if g in ann["a"] and g in ann["b"]:
            row["scored_fields_changed"] = [
                k for k in SCORED_FIELDS
                if content_hash(ann["a"][g].get(k)) != content_hash(ann["b"][g].get(k))]
        rows.append(row)
    keys = sorted(set(cfg["a"]) | set(cfg["b"]))
    return {"run_a": dirs["a"].name, "run_b": dirs["b"].name,
            "same_ranking_order": [g for g, _ in sorted(rank["a"].items(), key=lambda x: x[1][0])]
            == [g for g, _ in sorted(rank["b"].items(), key=lambda x: x[1][0])],
            "genes": rows,
            "config_differences": {k: {"a": cfg["a"].get(k), "b": cfg["b"].get(k)}
                                   for k in keys if cfg["a"].get(k) != cfg["b"].get(k)}}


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
        Tool("get_decision_trace",
             "Why a gene's bounded adaptive investigation stopped: outcome, decisions "
             "with rationale, action results.",
             {"gene": {"type": "string", "description": "HGNC symbol"},
              "run_id": _nullable("string", "Run id; null = latest run.")},
             get_decision_trace),
        Tool("get_run_provenance",
             "What a run used: start time, genes, prompt version, declared config "
             "(credential-free), and per-gene source snapshot and LLM-call metadata.",
             {"run_id": _nullable("string", "Run id; null = latest run."),
              "gene": _nullable("string", "Limit evidence to one gene; null = all.")},
             get_run_provenance),
        Tool("compare_runs",
             "Compare two runs: ranks and composites per gene, scored fields that "
             "differ, and config differences.",
             {"run_a": {"type": "string", "description": "First run id"},
              "run_b": {"type": "string", "description": "Second run id"}},
             compare_runs),
        Tool("run_pipeline_for_genes",
             "Start a new pipeline run. Costs money; the user must confirm first.",
             {"genes": {"type": "array", "items": {"type": "string"}},
              "disease_context": _nullable("string", "Disease; null = configured default.")},
             make_run_pipeline(confirm, runner), read_only=False),
    ]
    return {t.name: t for t in tools}


def build_read_only_tools() -> dict[str, Tool]:
    """Only the read-only tools. The execution tool is filtered out (its
    confirmation callback refuses regardless), so callers never receive it."""
    def refuse(summary: str) -> bool:
        return False
    return {n: t for n, t in build_tools(refuse).items() if t.read_only}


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

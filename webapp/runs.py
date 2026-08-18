"""Discovers and describes past runs under outputs/runs/.

Runs written before the launcher existed have no ``run_config.json``, so the
disease context and gene list are recovered from the lines ``pipeline.py`` has
always logged. That keeps the history tab useful for the runs already on disk
rather than starting empty.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = REPO_ROOT / "outputs" / "runs"

RUN_ID_RE = re.compile(r"^\d{8}_\d{6}$")

# Lines pipeline.py emits regardless of version — the fallback for older runs.
# MULTILINE so `$` anchors to each log line rather than the end of the file.
_CONTEXT_RE = re.compile(
    r"Running in disease context: (?P<context>.+?)\s*$", re.MULTILINE
)
_GENE_COUNT_RE = re.compile(r"Processing (?P<count>\d+) genes")
_TOP_TARGETS_RE = re.compile(r"Top 5 targets: \[(?P<targets>.*?)\]")

# Artifacts offered for download, in the order they appear in the UI. Files that
# a given run lacks are simply omitted.
DOWNLOADABLE = (
    "bioannot_report.html",
    "final_annotations.json",
    "prioritized_targets.tsv",
    "annotations.jsonl",
    "run_config.json",
    "target_genes.txt",
    "pipeline.log",
    "target_network.gpickle",
    "target_network_cytoscape.json",
    "target_network_cytoscape_targets.json",
    "target_network_cytoscape.cx2",
    "target_network_cytoscape_targets.cx2",
    "plots/target_network.png",
    "plots/score_breakdown.png",
    "plots/pathway_heatmap.png",
    "plots/cellxgene_expression.png",
)


def is_valid_run_id(run_id: str) -> bool:
    """Whether a string is a well-formed run id.

    Checked before any path is built from user input — this is a local tool, but
    an id like ``../../etc`` is trivially cheap to reject.
    """
    return bool(RUN_ID_RE.match(run_id or ""))


def run_dir_for(run_id: str) -> Path | None:
    """Resolve a run id to its directory, or None if it isn't a real run."""
    if not is_valid_run_id(run_id):
        return None
    candidate = (RUNS_ROOT / run_id).resolve()
    try:
        candidate.relative_to(RUNS_ROOT.resolve())
    except ValueError:
        return None  # escaped the runs root — refuse it
    return candidate if candidate.is_dir() else None


def safe_artifact_path(run_id: str, name: str) -> Path | None:
    """Resolve one downloadable artifact, or None if it isn't offered."""
    run_dir = run_dir_for(run_id)
    if run_dir is None or name not in DOWNLOADABLE:
        return None
    path = (run_dir / name).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _status_for(run_dir: Path) -> str:
    """Infer how far a run got from which artifacts it left behind."""
    if (run_dir / "bioannot_report.html").is_file():
        return "complete"
    if (run_dir / "final_annotations.json").is_file():
        return "partial"
    return "failed"


def _from_run_config(run_dir: Path) -> dict | None:
    path = run_dir / "run_config.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    config = payload.get("config") or {}
    return {
        "genes": payload.get("genes") or [],
        "disease_context": config.get("disease_context", ""),
        "extraction_model": config.get("extraction_model", ""),
        "merge_model": config.get("merge_model", ""),
    }


def _from_log(run_dir: Path) -> dict:
    """Recover what we can from pipeline.log, for runs predating run_config.json."""
    info = {"genes": [], "disease_context": "", "extraction_model": "",
            "merge_model": ""}
    log = run_dir / "pipeline.log"
    if not log.is_file():
        return info
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info

    context = _CONTEXT_RE.search(text)
    if context:
        info["disease_context"] = context["context"]

    models = re.search(r"Models: extraction=(\S+) merge=(\S+)", text)
    if models:
        info["extraction_model"], info["merge_model"] = models.group(1), models.group(2)

    # The gene symbols themselves aren't logged as a list, but the ranked output
    # is — and the annotations file names them outright when it exists.
    annotations = run_dir / "final_annotations.json"
    if annotations.is_file():
        try:
            info["genes"] = sorted(
                json.loads(annotations.read_text(encoding="utf-8")).keys()
            )
        except (json.JSONDecodeError, OSError, AttributeError):
            pass
    if not info["genes"]:
        gene_file = run_dir / "target_genes.txt"
        if gene_file.is_file():
            try:
                info["genes"] = [
                    line.strip().upper()
                    for line in gene_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                ]
            except OSError:
                pass
    if not info["genes"]:
        top = _TOP_TARGETS_RE.search(text)
        if top:
            info["genes"] = [
                g.strip().strip("'\"") for g in top["targets"].split(",") if g.strip()
            ]
    if not info["genes"]:
        count = _GENE_COUNT_RE.search(text)
        if count:
            info["genes"] = []
            info["gene_count"] = int(count["count"])
    return info


def _duration_seconds(run_dir: Path, started: datetime | None) -> float | None:
    """Wall-clock duration: the run id's timestamp to the log's last write.

    The directory's own ctime is not usable as a start time — it tracks the last
    metadata change, so it moves every time a file is added and ends up equal to
    the run's end. The run id records when the run actually began.
    """
    log = run_dir / "pipeline.log"
    if not log.is_file() or started is None:
        return None
    try:
        return max(0.0, log.stat().st_mtime - started.timestamp())
    except OSError:
        return None


def describe_run(run_dir: Path) -> dict:
    """Summarize one run for the history list."""
    run_id = run_dir.name
    info = _from_run_config(run_dir) or _from_log(run_dir)
    genes = info.get("genes") or []
    try:
        started_at = datetime.strptime(run_id, "%Y%m%d_%H%M%S")
    except ValueError:
        started_at = None
    duration = _duration_seconds(run_dir, started_at)
    return {
        "run_id": run_id,
        "started": started_at.isoformat(sep=" ") if started_at else run_id,
        "status": _status_for(run_dir),
        "disease_context": info.get("disease_context", ""),
        "genes": genes,
        "gene_count": len(genes) or info.get("gene_count", 0),
        "extraction_model": info.get("extraction_model", ""),
        "merge_model": info.get("merge_model", ""),
        "duration": round(duration) if duration is not None else None,
        "has_report": (run_dir / "bioannot_report.html").is_file(),
    }


def list_runs(limit: int | None = None) -> list[dict]:
    """All runs on disk, newest first."""
    if not RUNS_ROOT.is_dir():
        return []
    dirs = sorted(
        (d for d in RUNS_ROOT.iterdir() if d.is_dir() and is_valid_run_id(d.name)),
        key=lambda d: d.name,
        reverse=True,
    )
    if limit is not None:
        dirs = dirs[:limit]
    return [describe_run(d) for d in dirs]


def list_artifacts(run_id: str) -> list[dict]:
    """Downloadable files for a run, with sizes, in display order."""
    run_dir = run_dir_for(run_id)
    if run_dir is None:
        return []
    out = []
    for name in DOWNLOADABLE:
        path = run_dir / name
        if path.is_file():
            out.append({"name": name, "size": path.stat().st_size})
    return out

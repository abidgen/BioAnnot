"""Print and hash the effective config a run would use (V2 Phase 1B). No network, no LLM.

    env <run settings> python docs/experiments/2026-12-phase1/verify_config.py [--json OUT]

The hash covers every PipelineConfig field except run_dir (which differs per run
by design), so two runs with the same hash ran with the same effective settings.
`compare.py` computes the same hash from a finished run's run_config.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# Mirror pipeline.py:33 — .env is loaded before src.config is imported, and
# never overrides a variable set on the command line.
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from src.cache.hashing import stable_hash  # noqa: E402
from src.config import PipelineConfig  # noqa: E402
from src import orchestrator  # noqa: E402

EXCLUDED = {"run_dir"}


def config_hash(cfg: dict) -> str:
    return stable_hash({k: v for k, v in sorted(cfg.items()) if k not in EXCLUDED})


def prompt_version() -> str:
    text = (ROOT / "pipeline.py").read_text(encoding="utf-8")
    return re.search(r'EXTRACT_PROMPT_VERSION\s*=\s*"(\d+)"', text).group(1)


def main() -> None:
    cfg = PipelineConfig()
    raw = {k: (sorted(v) if isinstance(v, (set, frozenset)) else v)
           for k, v in asdict(cfg).items()}
    gene_file = Path(cfg.gene_list)
    out = {
        "extraction_model": cfg.extraction_model,
        "merge_model": cfg.merge_model,
        "adaptive_judge_model": cfg.adaptive_judge_model,
        "adaptive_policy": cfg.adaptive_policy,
        "enable_adaptive_loop": cfg.enable_adaptive_loop,
        "adaptive_precheck_confidence": cfg.adaptive_precheck_confidence,
        "adaptive_run_budget_calls": cfg.adaptive_run_budget_calls,
        "adaptive_max_passes": cfg.adaptive_max_passes,
        "extract_prompt_version": prompt_version(),
        "orchestrator_policy_version": orchestrator.POLICY_VERSION,
        "refusal_fallback_model": cfg.refusal_fallback_model or "(none)",
        "llm_effort": cfg.llm_effort or "(none)",
        "confidence_threshold": cfg.confidence_threshold,
        "confidence_threshold_by_model": cfg.confidence_threshold_by_model,
        "scoring_profile": cfg.scoring_profile,
        "disease_context": cfg.disease_context,
        "sources": {k: getattr(cfg, k) for k in (
            "enable_cellxgene", "enable_cbioportal", "enable_depmap", "enable_chembl",
            "enable_clinical_trials")},
        "cbioportal_study": cfg.cbioportal_study,
        "depmap_release": cfg.depmap_release,
        "cache_dir": cfg.cache_dir,
        "gene_list": str(gene_file),
        "gene_list_sha256": hashlib.sha256(gene_file.read_bytes()).hexdigest(),
        "config_hash": config_hash(raw),
    }
    print(json.dumps(out, indent=2))
    if len(sys.argv) == 3 and sys.argv[1] == "--json":
        Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

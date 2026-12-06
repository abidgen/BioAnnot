"""Compare scoring profiles on a finished run against held-out controls.

    python scripts/compare_profiles.py [RUN_DIR] [--profiles baseline_v1,experimental_v2]
                                       [--controls refs/evaluation/controls.json]

Pure post-hoc: reads the run's final_annotations.json, scores every profile
from the same records (no fetch, no LLM), and writes
``profile_comparison.tsv`` + ``profile_evaluation.json`` into the run dir.
See src/evaluation.py for the task, metric and held-out-set rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import scoring  # noqa: E402
from src.evaluation import evaluate, load_controls  # noqa: E402
from src.network import build_target_network  # noqa: E402
from src.utils import load_disease_context, resolve_run_dir  # noqa: E402


def compare_run(run_dir: Path, profiles: list[str], controls_path: Path) -> dict:
    annotations = json.loads((run_dir / "final_annotations.json").read_text())
    G = build_target_network(annotations)
    comparison = scoring.compare(G, profiles, load_disease_context()["context"])
    comparison.to_csv(run_dir / "profile_comparison.tsv", sep="\t", index=False)
    result = evaluate(comparison, profiles, load_controls(controls_path))
    (run_dir / "profile_evaluation.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--profiles", default="baseline_v1,experimental_v2")
    ap.add_argument("--controls", default="refs/evaluation/controls.json")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else resolve_run_dir()
    result = compare_run(run_dir, args.profiles.split(","), Path(args.controls))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

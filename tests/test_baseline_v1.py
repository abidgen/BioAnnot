"""Golden-fixture test: scoring on frozen annotations (plan Step 6, axis 1).

Each fixture under tests/fixtures/baseline_v1/ is a real pre-Step-0 run's
final_annotations.json + prioritized_targets.tsv, plus the disease-context
payload that run resolved (frozen so a later refresh of refs/disease_terms/
can't move the target). Re-scoring the frozen annotations must reproduce the
saved TSV byte-for-byte — no LLM call is involved, so this is the one place
"byte-identical" is the right bar. A deliberate scoring change (e.g. the
Step 1a missing-GTEx / druggability-fallback decisions) must update these
fixtures in the same commit and say so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import network

FIXTURES = Path(__file__).parent / "fixtures" / "baseline_v1"


@pytest.mark.parametrize("panel", ["rms", "nb"])
def test_scores_reproduce_frozen_baseline(panel, monkeypatch, tmp_path):
    d = FIXTURES / panel
    ctx = json.loads((d / "disease_context.json").read_text())
    ctx["scoring_terms"] = set(ctx["scoring_terms"])
    monkeypatch.setattr(network, "load_disease_context", lambda: ctx)

    annotations = json.loads((d / "final_annotations.json").read_text())
    scores = network.compute_priority_scores(
        network.build_target_network(annotations), ctx["context"]
    )
    out = tmp_path / "prioritized_targets.tsv"
    network.save_prioritized_tsv(scores, str(out))

    assert out.read_bytes() == (d / "prioritized_targets.tsv").read_bytes()

"""Scoring profiles (plan Step 6), by comparison axis.

Axis 1 (frozen annotations, byte-identical) lives in test_baseline_v1.py; here:
profile dispatch, v2's explicit missing-data policies and modality-conditioned
essentiality, paired comparison, and the evaluation metric.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import evaluation, scoring
from src.network import build_target_network, compute_priority_scores

FIXTURE = "tests/fixtures/baseline_v1/rms/final_annotations.json"


def _graph(records):
    return build_target_network(records)


def test_default_profile_is_baseline_v1_exactly():
    G = _graph(json.load(open(FIXTURE)))
    assert scoring.score(G, "rhabdomyosarcoma") == compute_priority_scores(G, "rhabdomyosarcoma")


def test_v2_only_by_explicit_choice_and_unknown_rejected():
    G = _graph({"A": {"confidence": 0.9}})
    assert scoring.score(G, profile="experimental_v2")[0]["safety_penalty_rule"]
    with pytest.raises(ValueError):
        scoring.score(G, profile="nope")


def _rec(**kw):
    return {"confidence": 1.0, "tractability": {"score": 0.0}, **kw}


def test_v2_failed_gtex_is_not_the_best_case():
    G = _graph({"A": _rec(evidence_status={"gtex": "failed"}),
                "B": _rec(evidence_status={"gtex": "unavailable"})})
    rows = {r["gene"]: r for r in scoring.score(G, profile="experimental_v2")}
    assert rows["A"]["safety_penalty"] == pytest.approx(0.80)
    assert rows["B"]["safety_penalty"] == 1.0
    base = {r["gene"]: r for r in scoring.score(G, profile="baseline_v1")}
    assert base["A"]["safety_penalty"] == 1.0   # the frozen v1 quirk, kept


def test_v2_druggability_fallback_is_reachable():
    G = _graph({"A": _rec(druggability_notes="kinase pocket",
                          evidence_status={"tractability": "observed_zero"})})
    assert scoring.score(G, profile="experimental_v2")[0]["druggability_score"] == 0.2
    assert scoring.score(G, profile="baseline_v1")[0]["druggability_score"] == 0.0


def _depmap(inside, outside, common=False):
    return {"status": "ok", "data": {"common_essential": common,
                                     "disease_lineage": {"fraction_dependent": inside},
                                     "other_lineages": {"fraction_dependent": outside}}}


def test_essentiality_is_modality_conditioned():
    G = _graph({
        "SM": _rec(modality={"modality_class": "small_molecule"}, depmap=_depmap(0.9, 0.1)),
        "AB": _rec(modality={"modality_class": "antibody_accessible"}, depmap=_depmap(0.9, 0.1)),
        "HK": _rec(modality={"modality_class": "small_molecule"},
                   depmap=_depmap(1.0, 1.0, common=True)),
    })
    rows = {r["gene"]: r for r in scoring.score(G, profile="experimental_v2")}
    assert rows["SM"]["essentiality_score"] == pytest.approx(0.8)
    assert rows["AB"]["essentiality_score"] == 0.0     # surface target: irrelevant
    assert rows["HK"]["essentiality_score"] == 0.0     # common essential: no window


def test_comparison_is_paired_on_the_same_records():
    G = _graph(json.load(open(FIXTURE)))
    df = scoring.compare(G, ["baseline_v1", "experimental_v2"], "rhabdomyosarcoma")
    assert set(df["gene"]) == set(json.load(open(FIXTURE)))
    assert {"baseline_v1_rank", "experimental_v2_rank"} <= set(df.columns)


def test_auc_metric():
    assert evaluation.auc(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == 1.0
    assert evaluation.auc(np.array([0.1, 0.9]), np.array([1, 0])) == 0.0
    assert evaluation.auc(np.array([0.5]), np.array([1])) is None


def test_evaluation_uses_held_out_controls_only():
    df = pd.DataFrame({"gene": ["P1", "P2", "N1", "N2"],
                       "v_composite": [0.9, 0.1, 0.8, 0.2]})
    controls = {"positives": ["P1", "P2"], "negatives": ["N1", "N2"],
                "held_out": ["P1", "N2"], "expert_order": []}
    out = evaluation.evaluate(df, ["v"], controls)
    assert out["n_held_out_positive"] == 1 and out["n_held_out_negative"] == 1
    assert out["profiles"]["v"]["auc"] == 1.0
    assert out["sufficient_for_promotion"] is False


def test_shipped_controls_template_is_well_formed():
    c = evaluation.load_controls("refs/evaluation/controls.json")
    assert set(c["held_out"]) <= set(c["positives"]) | set(c["negatives"])
    assert not set(c["positives"]) & set(c["negatives"])

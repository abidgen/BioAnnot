"""Profile evaluation with a defined task, metric and held-out set (plan Step 6).

Controls alone don't validate a promotion. Before any new weighted term is
promoted to a default profile, this module evaluates a **written-down task**:

    Task:     rank known-positive targets above known-negative controls for
              the disease context.
    Metric:   ROC AUC of the composite (Mann–Whitney U / n_pos·n_neg),
              computed only on the **held-out** controls — the ones never used
              to choose weights. A Spearman correlation against an expert
              ordering is reported when one is supplied.
    Controls: positives include surface-antigen-class targets (expected high
              despite little small-molecule/ChEMBL signal); negatives include
              common-essential housekeeping genes (expected low despite high
              DepMap essentiality) — directly testing modality conditioning.

The control file (``refs/evaluation/controls.json``) is curated by the lab;
the shipped one is a documented template, and a comparison on it is a
sanity check, not a promotion decision. Everything is vectorized over genes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

TASK = ("Rank known-positive targets above known-negative controls; metric is ROC AUC "
        "on held-out controls only.")


def load_controls(path) -> dict:
    """``{positives: [...], negatives: [...], held_out: [...], expert_order: [...]}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("positives", "negatives", "held_out"):
        data[key] = [g.upper() for g in data.get(key, [])]
    data["expert_order"] = [g.upper() for g in data.get("expert_order", [])]
    return data


def auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """ROC AUC via the rank-sum (ties averaged); None without both classes."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(comparison: pd.DataFrame, profiles: list[str], controls: dict) -> dict:
    """Per-profile metrics on the held-out controls present in ``comparison``."""
    held = set(controls["held_out"])
    pos, neg = set(controls["positives"]), set(controls["negatives"])
    df = comparison[comparison["gene"].isin(held & (pos | neg))]
    labels = df["gene"].isin(pos).to_numpy()
    out = {"task": TASK, "n_held_out_positive": int(labels.sum()),
           "n_held_out_negative": int((~labels).sum()), "profiles": {}}
    expert = [g for g in controls["expert_order"] if g in set(comparison["gene"])]
    for name in profiles:
        col = f"{name}_composite"
        metrics = {"auc": auc(df[col].to_numpy(), labels)}
        if len(expert) >= 3:
            ranked = comparison.set_index("gene").loc[expert, col].to_numpy()
            rho = spearmanr(-np.arange(len(expert)), ranked).statistic
            metrics["spearman_vs_expert"] = float(rho)
        out["profiles"][name] = metrics
    out["sufficient_for_promotion"] = bool(
        out["n_held_out_positive"] >= 5 and out["n_held_out_negative"] >= 5)
    out["note"] = ("Fewer than 5 held-out positives and negatives: a sanity check only, "
                   "not grounds to promote a profile." if not out["sufficient_for_promotion"]
                   else "Held-out set meets the minimum size for a promotion decision.")
    return out

"""Versioned scoring profiles (plan Step 6).

Profiles are pure functions over the already-assembled graph: switching or
comparing them never re-fetches, re-extracts or re-merges anything, and
``scoring_profile`` is in no cache key. Every profile is computed from the
*same* records, so a comparison isolates the formula from model variance.

* ``baseline_v1`` — ``network.compute_priority_scores`` exactly as today
  (byte-identical on the frozen fixtures, tests/test_baseline_v1.py),
  including its two known missing-data quirks, kept deliberately.
* ``experimental_v2`` — explicit per-term missing-data policy, plus two
  **experimental** terms. Reachable only via explicit config; not promoted
  until the documented evaluation (src/evaluation.py) supports it.

``experimental_v2`` policies (additive terms use a documented fixed value for
missing evidence — weights are never renormalized per target):

* safety (multiplicative): GTEx ``ok`` → the tier penalty; ``failed`` →
  ``gtex_tier2_penalty`` (risk unknown, so not the best case); ``unavailable``
  (gene absent from GTEx) → 1.0.
* druggability: tractability score when tractability is ``ok``; otherwise the
  literature ``druggability_notes`` fallback (0.2) — the fallback baseline_v1
  can never reach.
* essentiality (modality-conditioned, never flat): only for the target's own
  small-molecule / PROTAC modality — DepMap disease-lineage minus other-lineage
  dependent fraction, clipped to [0, 1]; 0 for common-essential genes. Antibody
  and no-modality targets, and missing DepMap data, contribute 0.
* alteration: cBioPortal altered fraction when ``ok``, else 0.
"""

from __future__ import annotations

from typing import Any, Callable

import networkx as nx

from src.config import config
from src.modality import PROTAC, SMALL_MOLECULE
from src.network import compute_priority_scores

V2_WEIGHTS = {"betweenness": 0.20, "degree": 0.10, "disease": 0.30, "druggability": 0.15,
              "cellxgene": 0.10, "essentiality": 0.10, "alteration": 0.05}
assert abs(sum(V2_WEIGHTS.values()) - 1.0) < 1e-9


def _status(attrs: dict, source: str) -> str | None:
    return (attrs.get("evidence_status") or {}).get(source)


def v2_safety_penalty(attrs: dict, cfg=config) -> tuple[float, str]:
    status = _status(attrs, "gtex")
    safety = attrs.get("safety_assessment") or {}
    if status == "failed":
        return cfg.gtex_tier2_penalty, "gtex_failed→tier2"
    if status == "unavailable":
        return 1.0, "gtex_absent→1.0"
    return float(safety.get("safety_penalty", 1.0)), "gtex"


def v2_druggability(attrs: dict) -> float:
    tract = attrs.get("tractability") or {}
    if _status(attrs, "tractability") in (None, "ok") and tract.get("score"):
        return float(tract["score"])
    return 0.2 if attrs.get("druggability_notes") else 0.0


def v2_essentiality(attrs: dict) -> float:
    if (attrs.get("modality") or {}).get("modality_class") not in (SMALL_MOLECULE, PROTAC):
        return 0.0
    depmap = attrs.get("depmap") or {}
    data = depmap.get("data") or {}
    if depmap.get("status") != "ok" or data.get("common_essential"):
        return 0.0
    inside = (data.get("disease_lineage") or {}).get("fraction_dependent") or 0.0
    outside = (data.get("other_lineages") or {}).get("fraction_dependent") or 0.0
    return float(min(max(inside - outside, 0.0), 1.0))


def v2_alteration(attrs: dict) -> float:
    cb = attrs.get("cbioportal") or {}
    if cb.get("status") != "ok":
        return 0.0
    return float(min((cb.get("data") or {}).get("frequency") or 0.0, 1.0))


def experimental_v2(G: nx.Graph, disease_filter: str | None = None) -> list[dict]:
    """Recompose the composite from baseline_v1's terms + v2 policies/terms."""
    rows = []
    for row in compute_priority_scores(G, disease_filter):
        attrs = G.nodes[row["gene"]]
        penalty, rule = v2_safety_penalty(attrs)
        terms = {
            "betweenness": row["betweenness"], "degree": row["degree"],
            "disease": min(row["disease_score"], 1.0),
            "druggability": v2_druggability(attrs),
            "cellxgene": row["cellxgene_score"],
            "essentiality": v2_essentiality(attrs),
            "alteration": v2_alteration(attrs),
        }
        composite = sum(V2_WEIGHTS[k] * v for k, v in terms.items()) \
            * row["confidence"] * penalty
        rows.append({**row, "composite": composite, "druggability_score": terms["druggability"],
                     "essentiality_score": terms["essentiality"],
                     "alteration_score": terms["alteration"],
                     "safety_penalty": penalty, "safety_penalty_applied": penalty < 1.0,
                     "safety_penalty_rule": rule})
    rows.sort(key=lambda r: r["composite"], reverse=True)
    return rows


PROFILES: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "baseline_v1": compute_priority_scores,
    "experimental_v2": experimental_v2,
}


def score(G: nx.Graph, disease_filter: str | None = None,
          profile: str | None = None) -> list[dict[str, Any]]:
    name = profile or config.scoring_profile
    if name not in PROFILES:
        raise ValueError(f"Unknown scoring profile {name!r}; known: {sorted(PROFILES)}")
    rows = PROFILES[name](G, disease_filter)
    return rows


def compare(G: nx.Graph, profiles: list[str], disease_filter: str | None = None):
    """Paired side-by-side ranks and composites (pandas DataFrame, one row per
    gene) for ``profiles``, all computed from the same graph."""
    import pandas as pd

    frames = []
    for name in profiles:
        rows = score(G, disease_filter, name)
        frames.append(pd.DataFrame({
            "gene": [r["gene"] for r in rows],
            f"{name}_composite": [r["composite"] for r in rows],
            f"{name}_rank": range(1, len(rows) + 1),
        }).set_index("gene"))
    return pd.concat(frames, axis=1).reset_index()

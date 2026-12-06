"""cBioPortal statistics + attach (plan Step 2) — report-only, no scoring weight.

Everything is computed from a panel snapshot (``src/fetchers/cbioportal.py``)
via boolean gene × sample matrices:

* ``per_gene_frequency`` — altered / profiled, with three never-collapsed
  statuses: ``ok``, ``observed_zero`` (profiled, nothing altered),
  ``not_profiled`` (no sample covered the gene). A gene with no validated
  Entrez ID is ``unavailable``.
* ``pairwise_stats`` — every eligible pair's 2×2 table over *jointly profiled*
  samples, built for all pairs at once from matrix products. Reported per pair:
  the **two-sided Fisher exact p-value on the uncorrected counts** (matching
  cBioPortal's mutual-exclusivity tab since Aug 2023); separately, a
  **Haldane–Anscombe-corrected odds ratio with a Woolf 95% CI** — its own
  estimator, never conflated with the Fisher p-value; and **Benjamini–Hochberg
  q-values across every eligible pair** (eligible = jointly profiled samples ≥
  the configured minimum; no other filtering of the family in v1).
* An optional hypermutation **sensitivity analysis** re-runs the same stats
  excluding samples above a TMB threshold, labeled as such — never the default.

v1 does no stratification at all (so it cannot stratify on a gene under test).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import fisher_exact, norm

from src.evidence import envelope

Z95 = float(norm.ppf(0.975))


def matrices(snapshot: dict, genes: list[str], exclude: set[str] | None = None):
    """``(sample_ids, profiled[G×S], altered[G×S])`` boolean matrices for
    ``genes`` (rows in the given order; unresolved genes are all-False)."""
    samples = [s["sampleId"] for s in snapshot["samples"]
               if not exclude or s["sampleId"] not in exclude]
    col = {sid: j for j, sid in enumerate(samples)}
    P = np.zeros((len(genes), len(samples)), dtype=bool)
    A = np.zeros_like(P)
    for i, gene in enumerate(genes):
        entrez = snapshot["genes"].get(gene)
        if entrez is None:
            continue
        for mat, field in ((P, "profiled"), (A, "altered")):
            idx = [col[s] for s in snapshot[field].get(str(entrez), []) if s in col]
            mat[i, idx] = True
    return samples, P, A & P


def per_gene_frequency(snapshot: dict, gene: str) -> dict:
    if gene not in snapshot["genes"]:
        return {"status": "unavailable", "altered": 0, "profiled": 0, "frequency": None}
    _, P, A = matrices(snapshot, [gene])
    profiled, altered = int(P.sum()), int(A.sum())
    if profiled == 0:
        status = "not_profiled"
    else:
        status = "ok" if altered else "observed_zero"
    return {"status": status, "altered": altered, "profiled": profiled,
            "frequency": altered / profiled if profiled else None}


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg q-values (vectorized; monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def contingency_tables(P: np.ndarray, A: np.ndarray):
    """All pairwise 2×2 counts over jointly profiled samples, as G×G matrices:
    ``a`` both altered, ``b`` row-only, ``c`` column-only, ``d`` neither, ``n``
    jointly profiled. ``A`` must already be masked to profiled samples."""
    Pi, Ai = P.astype(np.int64), A.astype(np.int64)
    n = Pi @ Pi.T
    a = Ai @ Ai.T
    b = Ai @ Pi.T - a
    c = Pi @ Ai.T - a
    d = n - a - b - c
    return a, b, c, d, n


def pairwise_stats(snapshot: dict, genes: list[str], min_joint: int,
                   fdr_threshold: float, exclude: set[str] | None = None) -> list[dict]:
    _, P, A = matrices(snapshot, genes, exclude)
    a, b, c, d, n = contingency_tables(P, A)
    iu, ju = np.triu_indices(len(genes), k=1)
    eligible = n[iu, ju] >= min_joint

    # Haldane–Anscombe (+0.5) odds ratio and Woolf CI — vectorized over pairs.
    aa, bb, cc, dd = (m[iu, ju] + 0.5 for m in (a, b, c, d))
    log_or = np.log(aa * dd / (bb * cc))
    se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)

    pvals = np.array([
        fisher_exact([[a[i, j], b[i, j]], [c[i, j], d[i, j]]], alternative="two-sided")[1]
        if ok else np.nan
        for i, j, ok in zip(iu, ju, eligible)
    ])
    q = np.full(pvals.shape, np.nan)
    q[eligible] = bh_fdr(pvals[eligible])

    rows = []
    for k, (i, j) in enumerate(zip(iu, ju)):
        row = {
            "gene_a": genes[i], "gene_b": genes[j],
            "jointly_profiled": int(n[i, j]),
            "table": {"both": int(a[i, j]), "a_only": int(b[i, j]),
                      "b_only": int(c[i, j]), "neither": int(d[i, j])},
            "eligible": bool(eligible[k]),
            "odds_ratio_corrected": float(np.exp(log_or[k])),
            "or_ci95_corrected": [float(np.exp(log_or[k] - Z95 * se[k])),
                                  float(np.exp(log_or[k] + Z95 * se[k]))],
            "or_estimator": "Haldane-Anscombe +0.5, Woolf 95% CI",
        }
        if eligible[k]:
            row.update(
                fisher_p=float(pvals[k]), fisher_test="two-sided exact, uncorrected counts",
                q_value_bh=float(q[k]), significant_fdr=bool(q[k] <= fdr_threshold),
                tendency="co-occurrence" if log_or[k] > 0 else "mutual exclusivity",
            )
        rows.append(row)
    return rows


def cohort_descriptor(snapshot: dict, cfg) -> dict:
    return {
        "study": snapshot["study"],
        "patients": len(snapshot["samples"]),
        "duplicate_samples_dropped": snapshot.get("duplicate_samples_dropped", 0),
        "profiles": snapshot["profiles"],
        "cohort_policy": ("one sample per patient (primary tumor first, then smallest "
                          "sample ID); profiled = any configured profile covered the "
                          "gene; altered = mutation or HOMDEL/AMP; no exclusions"),
        "min_jointly_profiled": cfg.cbioportal_min_profiled_samples,
        "fdr_threshold": cfg.cbioportal_fdr_threshold,
    }


def run_panel_analysis(snapshot: dict, genes: list[str], cfg) -> dict:
    """Primary pairwise analysis plus, only when configured, the labeled
    hypermutation sensitivity analysis."""
    result = {
        "cohort": cohort_descriptor(snapshot, cfg),
        "pairs": pairwise_stats(snapshot, genes, cfg.cbioportal_min_profiled_samples,
                                cfg.cbioportal_fdr_threshold),
    }
    threshold = cfg.cbioportal_hypermutation_tmb
    if threshold and threshold > 0:
        excluded = {s for s, v in snapshot.get("tmb", {}).items() if v > threshold}
        result["sensitivity_analysis"] = {
            "label": f"Sensitivity analysis: excluding {len(excluded)} hypermutated "
                     f"samples (TMB > {threshold}); the primary result above is "
                     "the main analysis",
            "excluded_samples": sorted(excluded),
            "pairs": pairwise_stats(snapshot, genes, cfg.cbioportal_min_profiled_samples,
                                    cfg.cbioportal_fdr_threshold, exclude=excluded),
        }
    return result


def attach_cbioportal(merged: dict, frequency: dict, study: str) -> dict:
    """Write ``merged['cbioportal']`` as a status envelope. Report-only: the
    scorer never reads it."""
    data = {k: v for k, v in frequency.items() if k != "status"}
    data["study"] = study
    merged["cbioportal"] = envelope(frequency["status"], data)
    return merged


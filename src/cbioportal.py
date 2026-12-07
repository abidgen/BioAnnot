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
* **Denominators by alteration type.** The snapshot keeps profiled/altered
  samples per type. The primary ("any alteration") analysis counts a sample
  only if it was profiled for **every** configured type — otherwise a sample
  without copy-number data would count as "not amplified". Each type is also
  analysed alone on its own (usually larger) denominator, as its own BH family.
* An optional hypermutation **sensitivity analysis** re-runs the same stats
  excluding samples above a TMB threshold, labeled as such — never the default.

v1 does no stratification at all (so it cannot stratify on a gene under test).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import fisher_exact, norm

from src.evidence import envelope

Z95 = float(norm.ppf(0.975))


TYPE_LABELS = {"MUTATION_EXTENDED": "mutation",
               "COPY_NUMBER_ALTERATION": "copy number (HOMDEL/AMP)"}


def _types(snapshot: dict, types: list[str] | None) -> list[str]:
    return list(types if types is not None else snapshot.get("alteration_types") or [])


def matrices(snapshot: dict, genes: list[str], exclude: set[str] | None = None,
             types: list[str] | None = None):
    """``(sample_ids, profiled[G×S], altered[G×S])`` boolean matrices for
    ``genes`` (rows in the given order; unresolved genes are all-False).

    ``types`` defaults to every alteration type in the snapshot. A sample is
    profiled only if profiled for **all** of ``types``, and altered if any of
    them reports an alteration there."""
    types = _types(snapshot, types)
    samples = [s["sampleId"] for s in snapshot["samples"]
               if not exclude or s["sampleId"] not in exclude]
    col = {sid: j for j, sid in enumerate(samples)}
    shape = (len(genes), len(samples))
    P = np.ones(shape, dtype=bool) if types else np.zeros(shape, dtype=bool)
    A = np.zeros(shape, dtype=bool)
    for i, gene in enumerate(genes):
        entrez = snapshot["genes"].get(gene)
        if entrez is None:
            P[i] = False
            continue
        for t in types:
            for mat, field in ((P, "profiled"), (A, "altered")):
                row = np.zeros(len(samples), dtype=bool)
                row[[col[s] for s in snapshot[field][t].get(str(entrez), []) if s in col]] = True
                mat[i] = mat[i] & row if field == "profiled" else mat[i] | row
    return samples, P, A & P


def _frequency(snapshot: dict, gene: str, types: list[str]) -> dict:
    _, P, A = matrices(snapshot, [gene], types=types)
    profiled, altered = int(P.sum()), int(A.sum())
    if profiled == 0:
        status = "not_profiled"
    else:
        status = "ok" if altered else "observed_zero"
    return {"status": status, "altered": altered, "profiled": profiled,
            "frequency": altered / profiled if profiled else None}


def per_gene_frequency(snapshot: dict, gene: str) -> dict:
    """Top-level fields are the "any alteration" result over samples profiled
    for every type; ``by_alteration_type`` gives each type on its own."""
    if gene not in snapshot["genes"]:
        return {"status": "unavailable", "altered": 0, "profiled": 0, "frequency": None}
    types = _types(snapshot, None)
    return {**_frequency(snapshot, gene, types),
            "alteration_types": types,
            "by_alteration_type": {t: _frequency(snapshot, gene, [t]) for t in types}}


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
                   fdr_threshold: float, exclude: set[str] | None = None,
                   types: list[str] | None = None) -> list[dict]:
    _, P, A = matrices(snapshot, genes, exclude, types)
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
    types = _types(snapshot, None)
    return {
        "study": snapshot["study"],
        "patients": len(snapshot["samples"]),
        "duplicate_samples_dropped": snapshot.get("duplicate_samples_dropped", 0),
        "profiles": snapshot["profiles"],
        "alteration_types": types,
        "cohort_policy": ("one sample per patient (primary tumor first, then smallest "
                          "sample ID); primary analysis = any alteration (mutation or "
                          "HOMDEL/AMP) over patients profiled for every alteration type ("
                          + ", ".join(TYPE_LABELS.get(t, t) for t in types) + "); each "
                          "type also tested alone on its own denominator, as a separate "
                          "FDR family; no exclusions"),
        "min_jointly_profiled": cfg.cbioportal_min_profiled_samples,
        "fdr_threshold": cfg.cbioportal_fdr_threshold,
    }


def _analysis(snapshot, genes, cfg, types, excluded=None) -> list[dict]:
    return pairwise_stats(snapshot, genes, cfg.cbioportal_min_profiled_samples,
                          cfg.cbioportal_fdr_threshold, exclude=excluded, types=types)


def run_panel_analysis(snapshot: dict, genes: list[str], cfg) -> dict:
    """Primary "any alteration" analysis, per-type analyses when more than one
    type is configured and, only when configured, the labeled hypermutation
    sensitivity analysis (same structure)."""
    types = _types(snapshot, None)
    per_type = len(types) > 1

    def block(excluded=None) -> dict:
        out = {"pairs": _analysis(snapshot, genes, cfg, types, excluded)}
        if per_type:
            out["by_alteration_type"] = {
                t: {"label": TYPE_LABELS.get(t, t),
                    "pairs": _analysis(snapshot, genes, cfg, [t], excluded)}
                for t in types}
        return out

    result = {"cohort": cohort_descriptor(snapshot, cfg), **block()}
    threshold = cfg.cbioportal_hypermutation_tmb
    if threshold and threshold > 0:
        excluded = {s for s, v in snapshot.get("tmb", {}).items() if v > threshold}
        result["sensitivity_analysis"] = {
            "label": f"Sensitivity analysis: excluding {len(excluded)} hypermutated "
                     f"samples (TMB > {threshold}); the primary result above is "
                     "the main analysis",
            "excluded_samples": sorted(excluded),
            **block(excluded),
        }
    return result


def attach_cbioportal(merged: dict, frequency: dict, study: str) -> dict:
    """Write ``merged['cbioportal']`` as a status envelope. Report-only: the
    scorer never reads it."""
    data = {k: v for k, v in frequency.items() if k != "status"}
    data["study"] = study
    merged["cbioportal"] = envelope(frequency["status"], data)
    return merged


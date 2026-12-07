"""Evidence status contract (plan Step 1a).

Every source's contribution to a gene record carries one of these statuses
alongside its data, so "no data" is never silently confused with "measured
zero" or "the fetch broke". Semantics are per-source, not generic — the
classifier helpers below are the single place each source's mapping is
decided:

- ``ok``            usable evidence was returned.
- ``observed_zero`` the source was queried for this exact gene and measured
                    nothing (e.g. a cBioPortal-profiled gene with zero altered
                    samples, an OpenTargets target with no tractability bucket).
- ``unavailable``   absence of evidence: the source has no record for the gene
                    (zero PubMed abstracts, gene missing from GTEx / Census).
- ``not_profiled``  the gene is outside what the source assays (cBioPortal
                    panel did not cover it) — distinct from observed_zero.
- ``skipped``       the source was disabled for this run by configuration.
- ``failed``        a transient error (download/transport). Never cached.
- ``refused``       the model declined (``stop_reason == "refusal"``). Never
                    cached as evidence; tracked in the attempt log instead.

New sources (cBioPortal, DepMap, ChEMBL, ClinicalTrials.gov) store
``{"status": ..., "data": ...}`` envelopes via :func:`envelope`. The pre-existing
record fields (``tractability``, ``safety_assessment``, ...) keep their shape so
existing consumers and the frozen ``baseline_v1`` fixtures are unaffected; their
statuses are recorded side-by-side in ``record["evidence_status"]``.
"""

from __future__ import annotations

from typing import Any, Literal

EvidenceStatus = Literal[
    "ok", "observed_zero", "unavailable", "not_profiled",
    "skipped", "failed", "refused",
]
STATUSES: frozenset[str] = frozenset(EvidenceStatus.__args__)

# Statuses describing a real, stable answer from the source — safe to cache.
# "failed" and "refused" are attempt outcomes, not evidence (see module doc).
CACHEABLE: frozenset[str] = STATUSES - {"failed", "refused"}

# Record field holding the per-source status map for pre-envelope fields.
STATUS_FIELD = "evidence_status"


def envelope(status: str, data: Any = None, reason: str = "") -> dict:
    """Wrap ``data`` with its ``status`` (validated) and an optional reason."""
    if status not in STATUSES:
        raise ValueError(f"Unknown evidence status {status!r}")
    out: dict = {"status": status, "data": data}
    if reason:
        out["reason"] = reason
    return out


def is_cacheable(status: str) -> bool:
    return status in CACHEABLE


def status_of(value: Any, default: str = "unavailable") -> str:
    """Status of an envelope, or ``default`` for a non-envelope / missing value."""
    if isinstance(value, dict) and value.get("status") in STATUSES:
        return value["status"]
    return default


def record_status(record: dict, source: str, status: str) -> None:
    """Set ``record['evidence_status'][source] = status`` (validated)."""
    if status not in STATUSES:
        raise ValueError(f"Unknown evidence status {status!r}")
    record.setdefault(STATUS_FIELD, {})[source] = status


# Report-only namespaces that keep their own per-source statuses at
# ``record[namespace]["source_status"]`` instead of in ``evidence_status``.
# ``evidence_status`` is a scored field (src/orchestrator.py:SCORED_FIELDS) and
# part of the orchestrator's decision-cache key, so a report-only source that
# wrote there would change that key when the source is switched on or off.
# The only shared contract such a namespace needs is the failure check below.
REPORT_STATUS_NAMESPACES = ("surface_evidence",)


def has_failure(record: dict) -> bool:
    """True if any source on the record ended ``failed`` — such a record must
    not be written to the shared cache, or the failure becomes permanent.
    Reads ``evidence_status`` and each report-only namespace's ``source_status``."""
    statuses = list((record.get(STATUS_FIELD) or {}).values())
    for ns in REPORT_STATUS_NAMESPACES:
        statuses += ((record.get(ns) or {}).get("source_status") or {}).values()
    return any(s == "failed" for s in statuses)


# ── Per-source classifiers ────────────────────────────────────────────────────
# One function per source so the semantics live in one place and are tested.

def classify_pubmed(data: dict | None) -> str:
    """Zero abstracts is absence of evidence, not a measured zero."""
    return "ok" if (data or {}).get("abstracts") else "unavailable"


def classify_record(data: dict | None) -> str:
    """UniProt / OpenTargets: an empty dict means the source has no entry."""
    return "ok" if data else "unavailable"


def classify_string(data: list | None) -> str:
    """STRING answered for this gene; no partner above threshold is a measured zero."""
    return "ok" if data else "observed_zero"


def classify_cellxgene(data: dict | None, enabled: bool = True) -> str:
    if not enabled:
        return "skipped"
    return "ok" if data else "unavailable"


def classify_tractability(buckets: list | None, target_found: bool) -> str:
    """No OpenTargets target at all → unavailable; a target with no applicable
    bucket → observed_zero (OpenTargets assessed it and found nothing)."""
    if not target_found:
        return "unavailable"
    return "ok" if buckets else "observed_zero"


def classify_gtex(table_loaded: bool, gene_present: bool) -> str:
    """A missing GTEx table is a transient failure (download), never a
    no-penalty answer; a gene absent from a loaded table is unavailable."""
    if not table_loaded:
        return "failed"
    return "ok" if gene_present else "unavailable"

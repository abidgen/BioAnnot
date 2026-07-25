"""OpenTargets tractability → a structured druggability signal for the composite.

OpenTargets publishes a per-target *tractability* assessment: a set of evidence
"buckets" per modality (small molecule / antibody / PROTAC / other-clinical),
each a boolean saying whether that bucket applies. This is curated structured
data, so — like Reactome pathways and STRING partners — it bypasses the LLM and is
attached to the merged record directly (``attach_tractability``), then reduced to a
single ``score`` in [0, 1] that feeds ``compute_priority_scores`` as the
druggability term. The literature-mined ``druggability_notes`` (PubMed) stays a
separate field; the network scorer falls back to it only when tractability is
absent, and the report shows the two sources separately.

Scoring is by the strongest evidence across all applicable buckets: clinical
precedent (an approved or clinical-stage drug against the target) outranks
structural/pocket tractability, which outranks mere family/accessibility signals.
Matching is keyword-based so minor OpenTargets bucket-label changes don't silently
drop to the default.
"""

from __future__ import annotations

# Modality codes OpenTargets uses, expanded for display.
MODALITY_LABELS = {
    "SM": "small molecule",
    "AB": "antibody",
    "PR": "PROTAC",
    "OC": "other clinical",
}


def bucket_score(bucket_id: str) -> float:
    """Map one tractability bucket name to a druggability weight in [0, 1].

    Clinical-precedence buckets score highest (a drug already reaches this target);
    structural/pocket evidence is mid; family/accessibility signals are low. An
    applicable-but-unrecognized bucket still scores a weak positive rather than 0,
    so a relabeled or newly added bucket is not silently ignored.
    """
    b = bucket_id.strip().lower()
    # Clinical precedence (any modality).
    if "approved drug" in b:
        return 1.0
    if "advanced clinical" in b:
        return 0.9
    if "phase 1 clinical" in b:
        return 0.8
    # Small-molecule structural / pocket evidence.
    if "structure with ligand" in b:
        return 0.55
    if "high-quality ligand" in b or "high quality ligand" in b:
        return 0.5
    if "high-quality pocket" in b or "high quality pocket" in b:
        return 0.45
    if "med-quality pocket" in b or "med quality pocket" in b:
        return 0.35
    if "druggable family" in b:
        return 0.3
    # Antibody accessibility (cell-surface / secreted localization).
    if "high conf" in b:
        return 0.4
    if "med conf" in b:
        return 0.3
    if "sigp or tmhmm" in b:
        return 0.3
    if "human protein atlas" in b:
        return 0.25
    # PROTAC.
    if "small molecule binder" in b:
        return 0.4
    if "ubiquitination" in b:
        return 0.3
    if "literature" in b:
        return 0.3
    if "half-life" in b or "half life" in b:
        return 0.25
    return 0.2  # applicable but unrecognized bucket → weak positive


def tractability_score(buckets: list[dict] | None) -> float:
    """Best (max) bucket score across all applicable buckets, or 0.0 if none."""
    return max((bucket_score(b.get("id", "")) for b in buckets or []), default=0.0)


def _top_bucket(buckets: list[dict]) -> dict | None:
    """The single highest-scoring applicable bucket (ties: first seen)."""
    return max(buckets, key=lambda b: bucket_score(b.get("id", "")), default=None)


def attach_tractability(merged: dict, buckets: list[dict] | None) -> dict:
    """Fold OpenTargets tractability into ``merged`` as a structured summary.

    Writes ``merged['tractability']`` = ``{score, top_bucket, modalities, buckets}``:
    the [0, 1] druggability score the network scorer consumes, the strongest
    bucket's name, the distinct modalities (expanded), and the applicable buckets
    themselves for the report. An empty/absent assessment yields a zeroed summary
    (``score == 0.0``, empty lists) rather than a missing key, so downstream reads
    are uniform.
    """
    buckets = [b for b in (buckets or []) if b.get("id")]
    top = _top_bucket(buckets)
    modalities = []
    for b in buckets:
        label = MODALITY_LABELS.get(b.get("modality", ""), b.get("modality", ""))
        if label and label not in modalities:
            modalities.append(label)
    merged["tractability"] = {
        "score": tractability_score(buckets),
        "top_bucket": top.get("id", "") if top else "",
        "modalities": modalities,
        "buckets": buckets,
    }
    return merged

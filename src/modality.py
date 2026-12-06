"""A target's own therapeutic modality, from its direct evidence (plan Step 3a).

Modality is classified per gene from the gene's **own** OpenTargets
tractability buckets — never inherited from a related antigen (B4GALNT1 the
enzyme is not "antibody-class" because GD2, the antigen it synthesizes, is;
see ``src.gene_identity.RELATED_ANTIGENS``).

Used to qualify report-only evidence (a surface antibody target's sparse
small-molecule ChEMBL record, or low cell-line essentiality, is uninformative)
and, in Step 6, to condition any essentiality term — never as a flat weight.
"""

from __future__ import annotations

from src.tractability import bucket_score

ANTIBODY = "antibody_accessible"
SMALL_MOLECULE = "small_molecule"
PROTAC = "protac_only"
NONE = "no_direct_modality"

# Buckets below this score are family/accessibility hints, not a modality.
_MIN_EVIDENCE = 0.3

# What cell-line essentiality and small-molecule bioactivity mean per class.
ESSENTIALITY_RELEVANCE = {
    ANTIBODY: "low — an antibody/CAR-T target acts by surface binding, so cell-line "
              "dependency is largely irrelevant to its rationale",
    SMALL_MOLECULE: "high — inhibiting an essential gene is the therapeutic mechanism",
    PROTAC: "high — degradation of an essential gene is the therapeutic mechanism",
    NONE: "informative for biology, but no direct modality exists yet",
}
SPARSE_CHEMBL_NOTE = {
    ANTIBODY: "Few or no small-molecule records is expected for an antibody-class "
              "target and says nothing about druggability.",
}


def classify_modality(tractability: dict | None) -> dict:
    """``{modality_class, modalities, evidence}`` from a record's tractability
    summary (``attach_tractability`` output). The class follows the strongest
    applicable bucket (clinical precedence > pocket > accessibility), so FGFR4's
    approved small molecules outrank a weak antibody-accessibility hint; ties
    go antibody > small molecule > PROTAC."""
    buckets = (tractability or {}).get("buckets") or []
    strong = [b for b in buckets if bucket_score(b.get("id", "")) >= _MIN_EVIDENCE]
    preference = {"AB": 3, "SM": 2, "PR": 1}
    best = max(strong, default=None, key=lambda b: (
        bucket_score(b.get("id", "")), preference.get(b.get("modality"), 0)))
    cls = {"AB": ANTIBODY, "SM": SMALL_MOLECULE, "PR": PROTAC}.get(
        (best or {}).get("modality"), NONE)
    return {"modality_class": cls,
            "modalities": sorted({b.get("modality") for b in strong if b.get("modality")}),
            "evidence": [b.get("id", "") for b in strong]}

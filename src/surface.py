"""Deterministic surface-evidence builder (V2 Phase 2). Report only.

Combines the three surface snapshots (src/fetchers/surface.py) into four
separate fields. No field here is read by the scorer (see
``src.orchestrator.SCORED_FIELDS``) and no LLM is involved.

1. ``membrane_localization``       UniProt curated location (+ HPA IF, cell lines)
2. ``extracellular_accessibility`` UniProt topology: TM / topological domains /
                                   GPI anchor / signal peptide
3. ``tissue_protein_expression``   HPA IHC on normal tissue (never field 4)
4. ``verified_surface_expression`` CSPA cell-surface-capture mass spectrometry only

Every observation carries source, source version, source ID, assay, reliability
and biological context. A missing annotation is ``unavailable``, never negative.

**A field's ``status`` describes acquisition, not biology.** ``ok`` means the
source returned evidence for this gene — MYCN's nuclear and B4GALNT1's Golgi
localization are both ``ok``. What the evidence *says* is in
:func:`interpret_surface_evidence` (``record["surface_evidence"]["interpretation"]``),
whose flags are ``None`` whenever the underlying field is not ``ok``.
"""

from __future__ import annotations

from src.evidence import envelope

OPEN_QUESTIONS = (
    "Antigen density (molecules per cell) is not measured by any source here.",
    "Surface expression on the disease's own tumour cells (patient samples) is not "
    "measured by any source here; cell-line evidence is not patient evidence.",
)

_SURFACE_WORDS = ("cell membrane", "plasma membrane", "cell surface")


def _context(species="Homo sapiens", tissue="", cell="", sample_type="", disease=""):
    return {"species": species, "tissue": tissue, "cell_type_or_line": cell,
            "sample_type": sample_type, "disease": disease}


def topology_class(up: dict) -> str:
    feats = up.get("features") or []
    tm = sum(f["type"] == "Transmembrane" for f in feats)
    gpi = any(f["type"] == "Lipidation" and "GPI" in f["description"] for f in feats)
    topos = " ".join(l["topology"] for l in up.get("subcellular_locations") or [])
    if gpi or "GPI-anchor" in topos:
        return "gpi_anchored"
    if tm > 1 or "Multi-pass" in topos:
        return "multi_pass"
    if tm == 1 or "Single-pass" in topos:
        for t in ("type I ", "type II ", "type III ", "type IV "):
            if f"Single-pass {t}" in topos + " ":
                return "single_pass_" + t.strip().split()[-1].lower()
        return "single_pass"
    return "no_membrane_topology"


def _membrane(up: dict | None, hpa: dict | None, gene: str) -> dict:
    obs = []
    for loc in (up or {}).get("subcellular_locations") or []:
        obs.append({"source": "UniProt", "source_version": up.get("release", ""),
                    "source_id": up.get("accession", ""), "assay": "curated annotation",
                    "reliability": ",".join(loc["evidence_codes"]) or "not stated",
                    "value": loc["location"], "topology": loc["topology"],
                    "context": _context()})
    if_block = (hpa or {}).get("subcellular_if")
    if if_block:
        lines = ", ".join(c["cell_line"] for c in if_block["cell_lines"]) or "not stated"
        for loc in if_block["locations"]:
            obs.append({"source": "HPA", "source_version": hpa.get("version", ""),
                        "source_id": hpa.get("ensembl_id", ""), "assay": "ICC/IF",
                        "reliability": if_block["reliability"],
                        "value": f"{loc['location']} ({loc['status']})",
                        "context": _context(cell=lines, sample_type="cell line")})
    values = [o["value"].lower() for o in obs]
    at_surface = any(w in v for v in values for w in _SURFACE_WORDS)
    # UniProt's bare "Membrane" (SL-0162) does not say which membrane.
    unspecified = any(v.split(" (")[0] == "membrane" for v in values)
    return envelope("ok" if obs else "unavailable",
                    {"observations": obs, "plasma_membrane_annotated": at_surface,
                     "unspecified_membrane_annotated": unspecified} if obs else None)


def _extracellular(up: dict | None) -> dict:
    if not up:
        return envelope("unavailable", None, "no UniProt topology record")
    cls = topology_class(up)
    feats = up.get("features") or []
    extra = [f for f in feats if f["type"] == "Topological domain"
             and "Extracellular" in f["description"]]
    gpi = cls == "gpi_anchored"
    if cls == "no_membrane_topology" and not extra:
        return envelope("unavailable", {"topology_class": cls},
                        "no membrane topology annotated — not evidence of absence")
    if gpi:
        accessible, basis = True, "GPI-anchored: the protein sits on the outer leaflet"
    elif extra:
        accessible = True
        basis = "extracellular domain(s) " + ", ".join(f"{f['start']}-{f['end']}" for f in extra)
    else:
        accessible = False
        basis = ("annotated domains are " + ", ".join(sorted({f["description"] for f in feats
                 if f["type"] == "Topological domain"})) + "; none extracellular")
    return envelope("ok", {
        "topology_class": cls, "extracellular_domain": accessible, "basis": basis,
        "transmembrane_segments": sum(f["type"] == "Transmembrane" for f in feats),
        "observations": [{"source": "UniProt", "source_version": up.get("release", ""),
                          "source_id": up.get("accession", ""),
                          "assay": "curated sequence features", "reliability":
                          ",".join(sorted({c for f in feats for c in f["evidence_codes"]}))
                          or "not stated", "context": _context()}]})


def _tissue(hpa: dict | None) -> dict:
    ihc = (hpa or {}).get("ihc_normal_tissue")
    if not ihc:
        return envelope("unavailable", None, "no HPA IHC normal-tissue data")
    return envelope("ok", {
        "summary": ihc["summary"], "note": "IHC staining is not surface verification",
        "observations": [{"source": "HPA", "source_version": hpa.get("version", ""),
                          "source_id": hpa.get("ensembl_id", ""), "assay": "IHC",
                          "reliability": ihc["reliability"], "value": t["level"],
                          "cell_types": t["cell_types"],
                          "context": _context(tissue=t["tissue"], sample_type="normal tissue")}
                         for t in ihc["tissues"]]})


# Sample-type words that S1 also uses as descriptions; never a disease.
SAMPLE_TYPE_WORDS = frozenset({"primary", "line", "cell line", "primary cells/tissue"})


def _verified(cspa: dict | None, context: dict[str, dict]) -> dict:
    if not cspa:
        return envelope("unavailable", None,
                        "not detected in the CSPA panel — not evidence of absence")
    obs = []
    for d in cspa["detections"]:
        ctx = context.get(d["experiment_tag"], {})
        kind = {"line": "cell line", "primary": "primary cells/tissue"}.get(
            ctx.get("sample_type", ""), "not stated")
        disease = ctx.get("disease", "")
        if disease.strip().lower() in SAMPLE_TYPE_WORDS:
            disease = ""  # a sample type is never a disease
        obs.append({"source": "CSPA", "source_version": cspa["dataset"],
                    "source_id": cspa["accession"],
                    "assay": "Cell Surface Capture LC-MS/MS (N-glycoproteins)",
                    "reliability": cspa["category"],
                    "protein_probability": d["protein_probability"],
                    "unique_peptides": d["unique_peptides"],
                    "context": {**_context(cell=d["experiment_tag"], sample_type=kind,
                                           disease=disease),
                                # verbatim S1 Table columns, kept apart from the disease
                                "source_sample_type": ctx.get("sample_type", ""),
                                "sample_description": ctx.get("description", ""),
                                "sample_origin": ctx.get("origin", ""),
                                "disease_basis": ctx.get("disease_basis", "") if disease else ""}})
    return envelope("ok", {"category": cspa["category"], "observations": obs})


STATUS_MEANING = ("A field's status says whether the source returned evidence "
                  "(acquisition), not whether the protein is on the cell surface.")


def interpret_surface_evidence(ev: dict) -> dict:
    """What the evidence says, separate from whether it was acquired. Each flag is
    None when its field is not ``ok`` (unavailable, failed): no data is not "no"."""
    def flag(name, key):
        env = ev.get(name) or {}
        return (env.get("data") or {}).get(key) if env.get("status") == "ok" else None

    cspa = ev.get("verified_surface_expression") or {}
    return {
        "status_meaning": STATUS_MEANING,
        "plasma_membrane_annotated": flag("membrane_localization", "plasma_membrane_annotated"),
        "unspecified_membrane_annotated": flag("membrane_localization",
                                               "unspecified_membrane_annotated"),
        "extracellular_domain_annotated": flag("extracellular_accessibility",
                                               "extracellular_domain"),
        "topology_class": flag("extracellular_accessibility", "topology_class"),
        "surface_detected_by_mass_spec": True if cspa.get("status") == "ok" else None,
        "note": ("None = not established by these sources. False = the retrieved record "
                 "contains no such annotation; it is never evidence that the protein is "
                 "absent from the plasma membrane (or has no extracellular domain) "
                 "experimentally. Neither is a negative call."),
    }


def build_surface_evidence(gene: str, up: dict | None, hpa: dict | None,
                           cspa: dict | None, cspa_context: dict[str, dict],
                           related_antigens: list[dict] | None = None) -> dict:
    """The four report-only fields, open questions and related antigens."""
    ev = {
        "membrane_localization": _membrane(up, hpa, gene),
        "extracellular_accessibility": _extracellular(up),
        "tissue_protein_expression": _tissue(hpa),
        "verified_surface_expression": _verified(cspa, cspa_context),
        "open_questions": list(OPEN_QUESTIONS),
        # Context only: an antigen this gene relates to (e.g. B4GALNT1 → GD2)
        # is never surface evidence for this gene's own protein.
        "related_antigens": [{**r, "note": "related antigen — not surface evidence for "
                              f"the {gene} protein"} for r in related_antigens or []],
    }
    ev["interpretation"] = interpret_surface_evidence(ev)
    return ev

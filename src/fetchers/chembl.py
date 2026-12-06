"""ChEMBL bioactivity (plan Step 3b) — report-only.

Two **separate** retrieval paths, never one path toggled by a flag:

* :func:`fetch_direct_target_evidence` — the gene's own protein, resolved via
  its *validated* UniProt accession (``src.gene_identity``), restricted to
  ``target_type = SINGLE PROTEIN``, human, assay type B/F, no
  ``data_validity_comment``. Assay confidence 9 (direct single-protein
  assignment) is direct evidence; confidence 8 (homology-based assignment) is
  kept only when the configured minimum allows it and is labeled
  ``homology_assigned: true``.
* :func:`fetch_related_antigen_evidence` — a curated non-protein antigen (GD2,
  ``CHEMBL3390823``) looked up by its own ChEMBL ID via drug mechanisms. A
  ganglioside has no UniProt accession and fails the SINGLE PROTEIN filter, so
  it could never come through the direct path.

pChEMBL values exist only for ``standard_relation == "="`` records by ChEMBL
convention, so the ``pchembl_value`` filter already excludes ``>``/``<``
records; ``standard_relation`` is still preserved and checked (test documents
the convention). Calculated descriptors are labeled **physicochemical
properties**, never "ADMET".
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from src.utils import retry

log = logging.getLogger("bio_annot.chembl")

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
MAX_PAGES = 5
PROPERTY_FIELDS = ("full_mwt", "alogp", "psa", "hba", "hbd", "num_ro5_violations")


async def _paged(client: httpx.AsyncClient, resource: str, key: str, params: dict) -> list:
    """Follow ChEMBL ``page_meta.next`` up to :data:`MAX_PAGES` pages."""
    url, out = f"{CHEMBL_API}/{resource}.json", []
    params = {**params, "format": "json"}
    for _ in range(MAX_PAGES):
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        body = resp.json()
        out.extend(body.get(key) or [])
        nxt = (body.get("page_meta") or {}).get("next")
        if not nxt:
            break
        url, params = f"https://www.ebi.ac.uk{nxt}", None
    return out


async def _by_ids(client, resource: str, key: str, id_field: str, ids: list[str]) -> list:
    out = []
    for i in range(0, len(ids), 50):
        out += await _paged(client, resource, key,
                            {f"{id_field}__in": ",".join(ids[i:i + 50]), "limit": 1000})
    return out


def summarize_activities(rows: list[dict]) -> dict:
    """Per-compound best pChEMBL and counts by assignment confidence (vectorized)."""
    if not rows:
        return {"n_records": 0, "n_compounds": 0, "best_pchembl": None,
                "direct_records": 0, "homology_records": 0, "top_compounds": []}
    df = pd.DataFrame(rows)
    df["pchembl_value"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
    best = (df.sort_values("pchembl_value", ascending=False, kind="stable")
              .drop_duplicates("molecule_chembl_id"))
    return {
        "n_records": int(len(df)),
        "n_compounds": int(best.shape[0]),
        "best_pchembl": float(df["pchembl_value"].max()),
        "direct_records": int((~df["homology_assigned"]).sum()),
        "homology_records": int(df["homology_assigned"].sum()),
        "top_compounds": best.head(10)[["molecule_chembl_id", "pchembl_value",
                                        "standard_type", "homology_assigned"]]
                         .to_dict("records"),
    }


@retry
async def fetch_direct_target_evidence(
    accession: str | None, min_pchembl: float, min_confidence: int,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """Filtered bioactivity for the gene's own protein; ``{}`` when no
    validated accession or no SINGLE PROTEIN human target exists."""
    if not accession:
        return {}
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        targets = await _paged(client, "target", "targets", {
            "target_components__accession": accession, "target_type": "SINGLE PROTEIN",
            "organism": "Homo sapiens"})
        if not targets:
            return {}
        target_id = targets[0]["target_chembl_id"]
        acts = await _paged(client, "activity", "activities", {
            "target_chembl_id": target_id, "pchembl_value__gte": min_pchembl,
            "assay_type__in": "B,F", "limit": 1000})
        acts = [a for a in acts if not a.get("data_validity_comment")]
        assays = await _by_ids(client, "assay", "assays", "assay_chembl_id",
                               sorted({a["assay_chembl_id"] for a in acts}))
        confidence = {a["assay_chembl_id"]: int(a.get("confidence_score") or 0)
                      for a in assays}
        kept = []
        for a in acts:
            conf = confidence.get(a["assay_chembl_id"], 0)
            if conf < min_confidence:
                continue
            kept.append({
                "molecule_chembl_id": a.get("molecule_chembl_id"),
                "pchembl_value": a.get("pchembl_value"),
                "standard_type": a.get("standard_type"),
                "standard_relation": a.get("standard_relation"),
                "assay_chembl_id": a["assay_chembl_id"],
                "assay_type": a.get("assay_type"),
                "target_confidence": conf,
                "homology_assigned": conf == 8,
                "organism": a.get("target_organism"),
            })
        summary = summarize_activities(kept)
        top_ids = [c["molecule_chembl_id"] for c in summary["top_compounds"]]
        molecules = await _by_ids(client, "molecule", "molecules",
                                  "molecule_chembl_id", top_ids) if top_ids else []
        props = {m["molecule_chembl_id"]: {
            "name": m.get("pref_name"), "max_phase": m.get("max_phase"),
            **{f: (m.get("molecule_properties") or {}).get(f) for f in PROPERTY_FIELDS}}
            for m in molecules}
        return {"target_chembl_id": target_id, "accession": accession,
                "filters": {"target_type": "SINGLE PROTEIN", "organism": "Homo sapiens",
                            "assay_types": ["B", "F"], "min_pchembl": min_pchembl,
                            "min_assay_confidence": min_confidence},
                "summary": summary, "records": kept,
                "physicochemical_properties": props}
    finally:
        if own:
            await client.aclose()


@retry
async def fetch_related_antigen_evidence(
    antigen_chembl_id: str, client: httpx.AsyncClient | None = None
) -> dict:
    """Drugs whose mechanism targets a curated (non-protein) antigen."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    try:
        mechs = await _paged(client, "mechanism", "mechanisms",
                             {"target_chembl_id": antigen_chembl_id, "limit": 1000})
        ids = sorted({m["molecule_chembl_id"] for m in mechs if m.get("molecule_chembl_id")})
        molecules = await _by_ids(client, "molecule", "molecules", "molecule_chembl_id", ids)
        names = {m["molecule_chembl_id"]: m for m in molecules}
        return {"antigen_chembl_id": antigen_chembl_id, "drugs": [{
            "molecule_chembl_id": m["molecule_chembl_id"],
            "name": (names.get(m["molecule_chembl_id"]) or {}).get("pref_name"),
            "max_phase": (names.get(m["molecule_chembl_id"]) or {}).get("max_phase"),
            "mechanism_of_action": m.get("mechanism_of_action"),
            "action_type": m.get("action_type"),
        } for m in mechs if m.get("molecule_chembl_id")]}
    finally:
        if own:
            await client.aclose()

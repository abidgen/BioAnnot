"""OpenTargets GraphQL fetcher: resolve a gene symbol and pull associations."""

from __future__ import annotations

import logging

import httpx

from src.utils import retry

log = logging.getLogger("bio_annot.opentargets")

OPENTARGETS_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"

_SEARCH_QUERY = """
query ($q: String!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 1}) {
    hits { id }
  }
}
"""

_TARGET_QUERY = """
query ($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    functionDescriptions
    pathways { pathway pathwayId }
    tractability { label modality value }
    drugAndClinicalCandidates {
      count
      rows { maxClinicalStage drug { id name drugType } }
    }
    associatedDiseases(page: {index: 0, size: 10}) {
      rows {
        disease { name id }
        score
      }
    }
  }
}
"""


class OpenTargetsGraphQLError(RuntimeError):
    """The response carried GraphQL ``errors`` — possibly with partial data.

    Raised rather than logged so a partial response is never treated as clean
    data; the snapshot isn't cached and the gene is retried on the next run.
    """


async def _graphql(client: httpx.AsyncClient, query: str, variables: dict) -> dict:
    """POST a GraphQL query and return the 'data' object."""
    resp = await client.post(
        OPENTARGETS_GRAPHQL,
        json={"query": query, "variables": variables},
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("errors"):
        raise OpenTargetsGraphQLError(str(payload["errors"])[:500])
    return payload.get("data") or {}


@retry
async def fetch_opentargets(gene_symbol: str, ensembl_id: str | None = None) -> dict:
    """Fetch a target's associations from OpenTargets.

    ``ensembl_id`` (validated by src/gene_identity.py) is used directly when
    given; otherwise the symbol is resolved via search. Either way the returned
    ``approvedSymbol`` must equal ``gene_symbol`` — a fuzzy search hit for a
    different gene returns ``{}`` (logged) instead of misattributed data.

    Returns a dict with ensembl_id, symbol, function_descriptions, pathways and
    disease_associations. Returns {} if the symbol cannot be resolved.
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 1. Resolve gene symbol -> Ensembl ID (unless identity supplied one).
        if not ensembl_id:
            search_data = await _graphql(client, _SEARCH_QUERY, {"q": gene_symbol})
            hits = search_data.get("search", {}).get("hits", [])
            if not hits:
                log.warning("OpenTargets: no target hit for %s", gene_symbol)
                return {}
            ensembl_id = hits[0].get("id", "")
            if not ensembl_id:
                log.warning("OpenTargets: empty Ensembl ID for %s", gene_symbol)
                return {}

        # 2. Fetch target associations.
        target_data = await _graphql(
            client, _TARGET_QUERY, {"ensemblId": ensembl_id}
        )

    target = target_data.get("target")
    if not target:
        log.warning("OpenTargets: no target record for %s (%s)", gene_symbol, ensembl_id)
        return {}
    approved = (target.get("approvedSymbol") or "").upper()
    if approved != gene_symbol.upper():
        log.warning("OpenTargets: %s resolved to %s (%s) — symbol mismatch, ignoring",
                    gene_symbol, approved, ensembl_id)
        return {}

    pathways = [
        {"pathway": p.get("pathway", ""), "pathwayId": p.get("pathwayId", "")}
        for p in (target.get("pathways") or [])
    ]

    # Tractability: keep only the buckets that actually apply (value == true).
    # OpenTargets names each bucket in ``label`` (e.g. "Approved Drug"); we store it
    # under ``id`` (the bucket identifier for our scorer) with the modality
    # (SM/AB/PR/OC). These bypass the LLM and are routed structurally into the
    # merged record, like pathways.
    tractability = [
        {"id": t.get("label", ""), "modality": t.get("modality", "")}
        for t in (target.get("tractability") or [])
        if t.get("value") and t.get("label")
    ]

    # Known drugs & clinical candidates: actual therapies hitting the target
    # (distinct from tractability, which is druggability *potential*). Deduped by
    # drug id — a drug recurs across the rows for different diseases. Routed
    # structurally into the merged record and listed in the report.
    known_drugs: list[dict] = []
    seen_drugs: set[str] = set()
    for row in ((target.get("drugAndClinicalCandidates") or {}).get("rows") or []):
        drug = row.get("drug") or {}
        drug_id = drug.get("id") or ""
        name = drug.get("name") or ""
        if not name or drug_id in seen_drugs:
            continue
        seen_drugs.add(drug_id)
        known_drugs.append({
            "id": drug_id,
            "name": name,
            "drug_type": drug.get("drugType") or "",
            "max_stage": row.get("maxClinicalStage") or "",
        })

    disease_rows = (target.get("associatedDiseases") or {}).get("rows") or []
    disease_associations = [
        {
            "name": row.get("disease", {}).get("name", ""),
            "id": row.get("disease", {}).get("id", ""),
            "score": row.get("score"),
        }
        for row in disease_rows
    ]

    result = {
        "ensembl_id": target.get("id", ensembl_id),
        "symbol": target.get("approvedSymbol", gene_symbol),
        "approved_name": target.get("approvedName", ""),
        "function_descriptions": target.get("functionDescriptions") or [],
        "pathways": pathways,
        "tractability": tractability,
        "known_drugs": known_drugs,
        "disease_associations": disease_associations,
    }
    log.info(
        "OpenTargets %s: %s, %d pathways, %d tractability buckets, "
        "%d known drugs, %d diseases",
        gene_symbol,
        result["ensembl_id"],
        len(pathways),
        len(tractability),
        len(known_drugs),
        len(disease_associations),
    )
    return result

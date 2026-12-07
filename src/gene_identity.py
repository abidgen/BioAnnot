"""Canonical gene identity, resolved once per gene (plan Step 1c).

Sources key genes differently — UniProt by accession, OpenTargets by Ensembl
ID, cBioPortal/DepMap by Entrez ID, GTEx/Census by (era-specific) symbol — and
the old fetchers each re-derived their own mapping (OpenTargets took the top
fuzzy search hit unverified). This module resolves one identity record per
gene from HGNC, then **validates every cross-reference against the source that
owns it** instead of assuming the chain HGNC → UniProt → Ensembl → Entrez
resolves cleanly. Each axis carries its own status:

    ok         validated: the owning source reports this gene's symbol
    ambiguous  several candidates (e.g. HGNC lists >1 UniProt accession)
    mismatch   the owning source reports a different symbol
    missing    HGNC lists no cross-reference on this axis
    unchecked  validation could not run (transport error)

Fetchers consume only ``ok`` cross-references; anything else falls back to the
fetcher's own symbol lookup, logged — so an edge case (withdrawn/merged symbol,
split UniProt entry) degrades visibly rather than silently misattributing data.

Also holds the curated **related-antigen** map (Step 3c): a typed relationship
between a gene and a non-protein antigen (B4GALNT1 *biosynthesizes* the GD2
ganglioside). It is never an alias — aliases drive the PubMed query, and
conflating GD2 into B4GALNT1's aliases would attribute antigen literature to
the enzyme.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from src.ncbi import ESUMMARY_URL, ncbi_get
from src.utils import retry

log = logging.getLogger("bio_annot.gene_identity")

HGNC_FETCH = "https://rest.genenames.org/fetch/symbol/{symbol}"
HGNC_PREV = "https://rest.genenames.org/fetch/prev_symbol/{symbol}"
HGNC_ALIAS = "https://rest.genenames.org/fetch/alias_symbol/{symbol}"
UNIPROT_ENTRY = "https://rest.uniprot.org/uniprotkb/{accession}"
OPENTARGETS_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"

AXES = ("entrez_id", "uniprot_accession", "ensembl_id")

# Curated, checked case by case — do not assume more exist. Verified: the
# approved neuroblastoma antibody dinutuximab beta (CHEMBL5315068) binds the GD2
# ganglioside (CHEMBL3390823), which B4GALNT1 (GD2 synthase) biosynthesizes.
RELATED_ANTIGENS: dict[str, list[dict]] = {
    "B4GALNT1": [{
        "gene": "B4GALNT1",
        "antigen": "GD2",
        "antigen_chembl_id": "CHEMBL3390823",
        "relationship": "biosynthesizes",
        "supporting_source": "ChEMBL target CHEMBL3390823; dinutuximab beta "
                             "(CHEMBL5315068) mechanism of action",
        "mapping_version": "1",
    }],
}


def related_antigens(gene: str) -> list[dict]:
    """Typed gene→antigen relationships for ``gene`` (empty for most genes)."""
    return [dict(r) for r in RELATED_ANTIGENS.get(gene.upper(), [])]


# ── HGNC ─────────────────────────────────────────────────────────────────────

async def _hgnc_docs(client: httpx.AsyncClient, url: str) -> list[dict]:
    resp = await client.get(url, headers={"Accept": "application/json"})
    resp.raise_for_status()
    return (resp.json().get("response") or {}).get("docs") or []


async def hgnc_record(client: httpx.AsyncClient, symbol: str) -> tuple[dict | None, str]:
    """HGNC record for ``symbol`` → ``(doc, how)``; ``how`` is ``approved``,
    ``previous_symbol`` or ``alias_symbol`` (a renamed/merged symbol resolves to
    its current one only when that is unique), or ``(None, reason)``."""
    docs = await _hgnc_docs(client, HGNC_FETCH.format(symbol=symbol))
    if docs:
        return docs[0], "approved"
    for how, url in (("previous_symbol", HGNC_PREV), ("alias_symbol", HGNC_ALIAS)):
        docs = await _hgnc_docs(client, url.format(symbol=symbol))
        if len(docs) == 1:
            return docs[0], how
        if len(docs) > 1:
            return None, f"ambiguous_{how}"
    return None, "not_found"


# ── Validators: each cross-reference checked against its owning source ────────

async def check_uniprot(client: httpx.AsyncClient, accession: str, symbol: str) -> str:
    resp = await client.get(UNIPROT_ENTRY.format(accession=accession),
                            params={"format": "json", "fields": "gene_primary,organism_id"})
    if resp.status_code == 404:
        return "mismatch"
    resp.raise_for_status()
    entry = resp.json()
    genes = entry.get("genes") or [{}]
    name = ((genes[0].get("geneName") or {}).get("value") or "").upper()
    taxon = (entry.get("organism") or {}).get("taxonId")
    return "ok" if name == symbol and taxon in (9606, None) else "mismatch"


async def check_ensembl(client: httpx.AsyncClient, ensembl_id: str, symbol: str) -> str:
    resp = await client.post(OPENTARGETS_GRAPHQL, json={
        "query": "query ($id: String!) { target(ensemblId: $id) { approvedSymbol } }",
        "variables": {"id": ensembl_id},
    })
    resp.raise_for_status()
    target = (resp.json().get("data") or {}).get("target") or {}
    return "ok" if (target.get("approvedSymbol") or "").upper() == symbol else "mismatch"


@retry
async def check_entrez(client: httpx.AsyncClient, entrez_id: str, symbol: str) -> str:
    # Shared NCBI limiter + API key: unthrottled, several genes at once got 429s
    # and their Entrez IDs fell to "unchecked" (cBioPortal/DepMap then skip them).
    resp = await ncbi_get(client, ESUMMARY_URL, {"db": "gene", "id": entrez_id,
                                                 "retmode": "json"})
    doc = ((resp.json().get("result") or {}).get(str(entrez_id))) or {}
    return "ok" if (doc.get("name") or "").upper() == symbol else "mismatch"


VALIDATORS = {
    "entrez_id": check_entrez,
    "uniprot_accession": check_uniprot,
    "ensembl_id": check_ensembl,
}


async def _validate(client, axis: str, value: str, symbol: str) -> str:
    try:
        return await VALIDATORS[axis](client, value, symbol)
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("identity %s: could not validate %s=%s (%s)", symbol, axis, value, exc)
        return "unchecked"


def _candidates(doc: dict) -> dict[str, list[str]]:
    def listify(v):
        return [str(x) for x in (v if isinstance(v, list) else [v]) if x]
    return {
        "entrez_id": listify(doc.get("entrez_id")),
        "uniprot_accession": listify(doc.get("uniprot_ids")),
        "ensembl_id": listify(doc.get("ensembl_gene_id")),
    }


async def resolve_gene_identity(
    symbol: str, client: httpx.AsyncClient | None = None
) -> dict:
    """Resolve and validate ``symbol``'s identity record.

    Returns ``{query_symbol, hgnc_symbol, hgnc_id, resolved_via, xrefs:
    {axis: {value, status, candidates}}, related_antigens}``. ``hgnc_symbol`` is
    None when HGNC can't resolve the symbol (``resolved_via`` says why).
    """
    symbol = symbol.upper()
    own = client is None
    client = client or httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    try:
        doc, how = await hgnc_record(client, symbol)
        record: dict = {"query_symbol": symbol, "resolved_via": how,
                        "hgnc_symbol": None, "hgnc_id": None, "xrefs": {},
                        "related_antigens": related_antigens(symbol)}
        if doc is None:
            record["xrefs"] = {a: {"value": None, "status": "missing", "candidates": []}
                               for a in AXES}
            return record
        current = (doc.get("symbol") or symbol).upper()
        record.update(hgnc_symbol=current, hgnc_id=doc.get("hgnc_id"))
        if current != symbol:
            log.warning("identity: %s resolves to current HGNC symbol %s (%s)",
                        symbol, current, how)

        candidates = _candidates(doc)
        single = {a: c[0] for a, c in candidates.items() if len(c) == 1}
        statuses = dict(zip(single, await asyncio.gather(
            *(_validate(client, a, v, current) for a, v in single.items()))))
        for axis in AXES:
            found = candidates[axis]
            status = ("missing" if not found else "ambiguous" if len(found) > 1
                      else statuses[axis])
            record["xrefs"][axis] = {"value": found[0] if len(found) == 1 else None,
                                     "status": status, "candidates": found}
        return record
    finally:
        if own:
            await client.aclose()


def validated(identity: dict | None, axis: str) -> str | None:
    """The cross-reference on ``axis`` only if it validated ``ok``, else None."""
    xref = ((identity or {}).get("xrefs") or {}).get(axis) or {}
    return xref.get("value") if xref.get("status") == "ok" else None


def classify_identity(identity: dict | None) -> str:
    """Evidence status for the identity record itself."""
    if not identity or not identity.get("hgnc_symbol"):
        return "unavailable"
    # A validator that couldn't run is a transient failure: don't cache it.
    if any(x.get("status") == "unchecked" for x in identity.get("xrefs", {}).values()):
        return "failed"
    return "ok"

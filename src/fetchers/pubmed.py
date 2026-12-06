"""PubMed/Entrez fetcher: search PMIDs and fetch abstracts via NCBI E-utilities."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import xmltodict

from src.aio import RateLimiter
from src.config import config
from src.gene_aliases import load_cached_gene_aliases
from src.utils import (
    retry,
    validate_pmids,
    load_disease_context,
    broad_query_clause,
)

log = logging.getLogger("bio_annot.pubmed")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# NCBI E-utilities policy: 3 requests/s, 10 with an API key. One limiter for
# every PubMed request in the process, independent of gene concurrency.
NCBI_LIMITER = RateLimiter(10.0 if config.ncbi_api_key else 3.0)


def _entrez_params() -> dict:
    """Common Entrez params: email (NCBI policy) and optional API key."""
    params: dict[str, str] = {}
    if config.ncbi_email:
        params["email"] = config.ncbi_email
    if config.ncbi_api_key:
        params["api_key"] = config.ncbi_api_key
    return params


def _as_list(value) -> list:
    """Normalize an xmltodict node that may be a dict, list, or None to a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


@retry
async def _esearch(term: str, retmax: int) -> list[str]:
    """Run one relevance-ranked ESearch and return its raw ID list."""
    params = {
        "db": "pubmed",
        "term": term,
        "retmax": str(retmax),
        "retmode": "json",
        # Rank by relevance so the abstracts that survive the extractor's
        # word-budget truncation are the most on-target, not merely the newest.
        "sort": "relevance",
        **_entrez_params(),
    }
    await NCBI_LIMITER.wait()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(ESEARCH_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
    return data.get("esearchresult", {}).get("idlist", [])


def build_gene_clause(gene: str) -> str:
    """Build the gene half of the PubMed query: symbol + aliases, anchored.

    Searches the symbol and every cached alias in ``[tiab]``, so a hit is a paper
    that actually *discusses* the gene rather than one that merely carries it in
    an index term. Aliases come from the startup-populated cache
    (``src.gene_aliases``); with none, this degrades to the bare symbol.

    ``[gene]`` is unioned in only when ``PUBMED_INCLUDE_GENE_FIELD`` is set — see
    ``config.pubmed_include_gene_field`` for the measurements behind that default.
    """
    aliases = load_cached_gene_aliases(gene) or []
    parts = [f"{gene}[tiab]"]
    parts += [f'"{a}"[tiab]' for a in aliases]
    if config.pubmed_include_gene_field:
        parts.append(f"{gene}[gene]")
    return " OR ".join(parts)


async def search_pmids(
    gene: str,
    max_results: int = config.pubmed_max_results,
    limit: int = config.pubmed_extract_limit,
) -> list[str]:
    """Search PubMed for PMIDs about a gene in the configured disease context.

    Builds a gene-anchored query — the symbol plus its cached aliases in
    ``[tiab]``, AND the disease OR-clause — and fetches up to ``max_results``
    candidates ranked by relevance (not the ESearch default of most-recent). The
    candidate pool is deliberately deeper than ``limit`` so ``validate_pmids()``
    drops don't erode the top relevance-ranked hits.

    If that precise query under-fills the extraction budget (fewer than ``limit``
    validated PMIDs — a sparsely-published gene), it backfills from a broader
    query that drops the ``[tiab]`` anchor and adds the generic "disease"
    catch-all. Backfilled PMIDs are appended *after* the precise hits, so
    on-target papers always occupy the earliest slots.

    Returns validated PMID strings (digits only, 7-8 chars).
    """
    payload = load_disease_context()
    disease_clause = " OR ".join(payload["pubmed_query_terms"])
    term = f"({build_gene_clause(gene)}) AND ({disease_clause})"

    pmids = validate_pmids(await _esearch(term, max_results))

    if len(pmids) < limit:
        broad_term = f"{gene}[gene] AND ({broad_query_clause(payload)})"
        log.info(
            "search_pmids(%s): only %d precise hits (< limit=%d); backfilling "
            "with broader query.", gene, len(pmids), limit,
        )
        seen = set(pmids)
        extra = [p for p in validate_pmids(await _esearch(broad_term, max_results))
                 if p not in seen]
        pmids += extra

    pmids = pmids[:limit]
    log.info(
        "search_pmids(%s): %d PMIDs after validation (pool=%d, limit=%d)",
        gene, len(pmids), max_results, limit,
    )
    return pmids


@retry
async def fetch_abstracts(pmids: list[str]) -> list[dict[str, Any]]:
    """Fetch abstract records for a list of PMIDs.

    Returns a list of dicts: {pmid, title, abstract, year, journal}.
    Structured AbstractText (a list) is joined with spaces; missing abstracts
    yield an empty string and a warning.
    """
    if not pmids:
        return []

    params = {
        "db": "pubmed",
        "retmode": "xml",
        "id": ",".join(pmids),
        **_entrez_params(),
    }

    await NCBI_LIMITER.wait()
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(EFETCH_URL, params=params)
        resp.raise_for_status()
        parsed = xmltodict.parse(resp.text)

    articles = _as_list(
        parsed.get("PubmedArticleSet", {}).get("PubmedArticle")
    )

    results: list[dict] = []
    for art in articles:
        citation = art.get("MedlineCitation", {})
        pmid = _extract_pmid(citation)
        article = citation.get("Article", {})

        title = _extract_text(article.get("ArticleTitle"))
        abstract = _extract_abstract(article)
        year = _extract_year(article)
        journal = _extract_text(article.get("Journal", {}).get("Title"))

        if not abstract:
            log.warning("No abstract for PMID %s", pmid)

        results.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "year": year,
                "journal": journal,
            }
        )

    log.info("fetch_abstracts: parsed %d records", len(results))
    return results


def _extract_pmid(citation: dict) -> str:
    """PMID may be a plain string or a dict with a '#text' key."""
    pmid = citation.get("PMID")
    if isinstance(pmid, dict):
        return str(pmid.get("#text", ""))
    return str(pmid) if pmid is not None else ""


def _extract_text(node) -> str:
    """Extract text from a node that may be a string or a dict with '#text'."""
    if node is None:
        return ""
    if isinstance(node, dict):
        return str(node.get("#text", "")).strip()
    return str(node).strip()


def _extract_abstract(article: dict) -> str:
    """Join AbstractText nodes (handles structured abstracts as a list)."""
    abstract_node = article.get("Abstract", {})
    if not abstract_node:
        return ""
    texts = _as_list(abstract_node.get("AbstractText"))
    parts = [_extract_text(t) for t in texts]
    return " ".join(p for p in parts if p)


def _extract_year(article: dict) -> str:
    """Pull publication year from Journal > JournalIssue > PubDate."""
    pub_date = (
        article.get("Journal", {})
        .get("JournalIssue", {})
        .get("PubDate", {})
    )
    if not isinstance(pub_date, dict):
        return ""
    if pub_date.get("Year"):
        return str(pub_date["Year"])
    # MedlineDate is a free-text fallback, e.g. "2019 Jan-Feb".
    medline = pub_date.get("MedlineDate", "")
    return str(medline)[:4] if medline else ""

"""Auto-derive a disease's synonym/search-term set from a single label.

The pipeline focuses on one ``DISEASE_CONTEXT`` (e.g. "neuroblastoma"), and both
the PubMed query and the prioritization scorer need a set of related terms
(synonyms, abbreviations, subtypes). Maintaining that list by hand — the old
``DISEASE_TERMS`` env var — is tedious. This module derives it automatically and
caches the result, so setting ``DISEASE_CONTEXT`` is enough.

Two complementary sources are unioned:

  1. **MeSH** (``_fetch_mesh_terms``) — NCBI's MeSH descriptor entry terms for the
     label. Authoritative, deterministic, and aligned with the vocabulary PubMed
     is indexed on, so these anchor the query OR-clause.
  2. **LLM** (``_llm_expand_terms``) — a small forced-tool call at temperature 0
     that fills the gaps MeSH misses: common abbreviations, risk strata, and
     colloquial subtypes.

``ensure_disease_terms`` runs both once at pipeline startup, merges + caps them,
and writes ``refs/disease_terms/{slug}.json`` (the cache read by
``utils.load_disease_context``). It degrades gracefully: either source may fail
and the other still populates the cache; if both yield nothing, no cache is
written (so a transient failure retries next run) and the pipeline falls back to
the context label alone. A manual ``DISEASE_TERMS`` override or
``AUTO_DISEASE_TERMS=false`` skips population entirely.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path

import httpx

from src.config import config
from src.llm import call_tool
from src.utils import (
    build_disease_payload,
    disease_terms_cache_path,
    retry,
)

log = logging.getLogger("bio_annot.disease_terms")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

CACHE_SCHEMA_VERSION = 1

EXPANSION_TOOL = [{
    "name": "expand_disease_terms",
    "description": (
        "Expand a disease label into synonyms and the best PubMed query terms."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query_terms": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "The 2-3 single best terms for a PubMed OR-clause: the "
                    "canonical disease name and its most common abbreviation. "
                    "Keep this short and high-precision."
                ),
            },
            "synonyms": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Synonyms, abbreviations, major subtypes, and closely "
                    "related disease names useful for matching disease mentions "
                    "in text. Prefer standard MeSH/MONDO terminology."
                ),
            },
        },
        "required": ["query_terms", "synonyms"],
    },
}]

_EXPANSION_SYSTEM_PROMPT = (
    "You are a biomedical terminology expert. Given a single disease-context "
    "label, return its canonical synonyms, common abbreviations, major clinical "
    "subtypes, and closely related disease names — the terms a researcher would "
    "OR together to find all relevant PubMed literature and to match disease "
    "mentions in abstracts. Prefer standard MeSH/MONDO terminology. Do NOT "
    "include unrelated diseases, gene names, or generic words like 'disease' or "
    "'cancer' unless the label itself is that generic."
)


def _entrez_params() -> dict:
    """Common Entrez params: email (NCBI policy) and optional API key."""
    params: dict[str, str] = {}
    if config.ncbi_email:
        params["email"] = config.ncbi_email
    if config.ncbi_api_key:
        params["api_key"] = config.ncbi_api_key
    return params


# How many MeSH descriptor candidates to pull before choosing the best match.
# ESearch relevance ranking can float a near-miss descriptor to the top (e.g.
# "neuroblastoma" → "Esthesioneuroblastoma, Olfactory"), so we fetch a few and
# prefer the descriptor whose entry terms contain an exact match to the label.
_MESH_CANDIDATES = 5


@retry
async def _fetch_mesh_terms(context: str) -> list[str]:
    """Return MeSH entry terms (synonyms) for a disease label, or [].

    Resolves the label to MeSH descriptor candidates via ESearch, reads each
    candidate's ``ds_meshterms`` via ESummary, and returns the entry terms of the
    descriptor that *exactly* contains the label (case-insensitive) — falling
    back to the top-ranked candidate only if none matches exactly. This avoids
    ESearch relevance quirks silently anchoring on a near-miss descriptor. Any
    resolution failure returns ``[]`` so the caller can fall back to LLM-only.
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        search = await client.get(ESEARCH_URL, params={
            "db": "mesh",
            "term": context,
            "retmode": "json",
            "retmax": str(_MESH_CANDIDATES),
            **_entrez_params(),
        })
        search.raise_for_status()
        idlist = search.json().get("esearchresult", {}).get("idlist", [])
        if not idlist:
            log.info("No MeSH descriptor for %r", context)
            return []

        summary = await client.get(ESUMMARY_URL, params={
            "db": "mesh",
            "id": ",".join(idlist),
            "retmode": "json",
            **_entrez_params(),
        })
        summary.raise_for_status()
        result = summary.json().get("result", {})

    # Prefer the candidate whose entry terms contain the label verbatim; else the
    # top-ranked one (idlist[0]).
    target = context.strip().lower()
    chosen_terms: list[str] = []
    fallback_terms: list[str] = []
    for i, uid in enumerate(idlist):
        terms = [str(t).strip() for t in result.get(uid, {}).get("ds_meshterms", [])
                 if str(t).strip()]
        if i == 0:
            fallback_terms = terms
        if any(t.lower() == target for t in terms):
            chosen_terms = terms
            break

    terms = chosen_terms or fallback_terms
    log.info(
        "MeSH terms for %r: %d (%s%s)",
        context, len(terms), terms[:5], "" if chosen_terms else " [no exact match, top hit]",
    )
    return terms


async def _llm_expand_terms(context: str) -> dict:
    """Expand a disease label via a small forced-tool LLM call (temp 0).

    Returns ``{"query_terms": [...], "synonyms": [...]}``; ``{}`` on any failure
    so the caller can fall back to the MeSH-only set.
    """
    try:
        result, _usage = await call_tool(
            model=config.disease_term_model,
            system_prompt=_EXPANSION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Disease context: {context}"}],
            tools=EXPANSION_TOOL,
            tool_name="expand_disease_terms",
            max_tokens=1024,
            label=f"disease_terms[{context}]",
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001 — never fail a run over term expansion
        log.warning("LLM disease-term expansion failed for %r: %s", context, exc)
        return {}

    query_terms = [str(t).strip() for t in result.get("query_terms", []) if str(t).strip()]
    synonyms = [str(t).strip() for t in result.get("synonyms", []) if str(t).strip()]
    log.info(
        "LLM terms for %r: %d query, %d synonyms", context, len(query_terms), len(synonyms)
    )
    return {"query_terms": query_terms, "synonyms": synonyms}


def _merge_and_write(
    context: str,
    mesh_terms: list[str],
    llm: dict,
    path: Path,
) -> dict:
    """Union the two sources, cap synonyms, build the payload, and cache it.

    MeSH entry terms anchor the PubMed OR-clause; the LLM's ``query_terms`` back
    them up. All terms feed ``scoring_terms`` (capped at
    ``config.disease_terms_max``). Writes the cache JSON as a side effect and
    returns the runtime payload (``scoring_terms`` as a set).
    """
    llm_query = llm.get("query_terms", [])
    llm_synonyms = llm.get("synonyms", [])

    # Order-preserving union for scoring: context, MeSH terms, then LLM terms.
    scoring_ordered: list[str] = []
    seen: set[str] = set()
    for term in [context, *mesh_terms, *llm_query, *llm_synonyms]:
        low = term.lower()
        if low and low not in seen:
            seen.add(low)
            scoring_ordered.append(term)
    # Cap (keep the context + earliest/most-authoritative terms).
    scoring_ordered = scoring_ordered[: max(1, config.disease_terms_max)]

    # Prefer MeSH entry terms for the query clause, then the LLM's picks.
    preferred_query = mesh_terms + [q for q in llm_query if q.lower()
                                    not in {m.lower() for m in mesh_terms}]

    payload = build_disease_payload(context, scoring_ordered, preferred_query)

    cache_record = {
        "context": context,
        "pubmed_query_terms": payload["pubmed_query_terms"],
        "scoring_terms": sorted(payload["scoring_terms"]),
        "provenance": {"mesh": mesh_terms, "llm": llm_query + llm_synonyms},
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache_record, indent=2), encoding="utf-8")
    log.info(
        "Wrote %d disease terms for %r → %s (query=%s)",
        len(cache_record["scoring_terms"]), context, path, payload["pubmed_query_terms"],
    )
    return payload


async def ensure_disease_terms(context: str) -> dict | None:
    """Populate the disease-terms cache for ``context`` if needed (startup hook).

    No-ops (returns ``None``) when auto-derivation is disabled, a manual
    ``DISEASE_TERMS`` override is set, or a fresh cache already exists (unless
    ``REFRESH_DISEASE_TERMS`` forces regeneration). Otherwise fetches MeSH + LLM
    terms, merges, and writes the cache. Safe to call from an async context; the
    subsequent ``load_disease_context()`` reads the cache synchronously.
    """
    if not config.auto_disease_terms:
        log.info("AUTO_DISEASE_TERMS disabled; using manual/fallback disease terms.")
        return None
    if os.getenv("DISEASE_TERMS", "").strip():
        log.info("DISEASE_TERMS set manually; skipping auto-derivation for %r.", context)
        return None

    path = disease_terms_cache_path(context)
    if path.is_file() and not config.refresh_disease_terms:
        log.info("Disease-terms cache present for %r (%s); reusing.", context, path)
        return None

    log.info("Deriving disease terms for %r (MeSH + LLM)…", context)
    try:
        mesh_terms = await _fetch_mesh_terms(context)
    except Exception as exc:  # noqa: BLE001 — MeSH failure must not abort the run
        log.warning("MeSH lookup failed for %r: %s", context, exc)
        mesh_terms = []

    llm = await _llm_expand_terms(context)

    if not mesh_terms and not llm.get("query_terms") and not llm.get("synonyms"):
        log.warning(
            "No disease terms derived for %r from either source; leaving cache "
            "unwritten so it retries next run (falling back to the label alone).",
            context,
        )
        return None

    return _merge_and_write(context, mesh_terms, llm, path)

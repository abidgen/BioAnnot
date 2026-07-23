"""Auto-derive PubMed search aliases for a gene symbol.

The PubMed query anchors on the gene symbol in ``[tiab]`` so that fetched
abstracts are actually *about* the gene. That anchoring is only as good as the
names it searches for, and a symbol alone misses a large share of the literature:
PubMed's ``[gene]`` field does **not** carry a usable alias index (measured, in a
neuroblastoma context: ``CD276[gene]`` → 36 hits vs ``"B7-H3"[tiab]`` → 59;
``B4GALNT1[gene]`` → 9 vs ``"GD2 synthase"[tiab]`` → 20). Without aliases the
majority of CD276's neuroblastoma literature is invisible to the pipeline.

Two complementary sources are unioned, mirroring ``src/disease_terms.py``:

  1. **NCBI Gene** (``_fetch_ncbi_aliases``) — ``esearch db=gene`` → ``esummary``,
     yielding ``otheraliases`` plus the official ``description``. Authoritative
     and deterministic; supplies e.g. ``CD276 → B7-H3`` and ``GPC2 → glypican 2``.
  2. **LLM** (``_llm_expand_aliases``) — one forced-tool call at temperature 0 for
     the widely-used common names NCBI omits, e.g. ``B4GALNT1 → GD2 synthase``.

``ensure_gene_aliases`` runs both once per gene at startup and caches
``refs/gene_aliases/{GENE}.json``. It degrades gracefully: either source may fail
and the other still populates the cache; if both yield nothing, only the symbol is
cached (the query still works, just unexpanded). ``AUTO_GENE_ALIASES=false`` skips
derivation entirely, and ``search_pmids`` then simply searches the bare symbol.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import re
from pathlib import Path

import httpx

from src.config import config
from src.llm import call_tool
from src.utils import retry

log = logging.getLogger("bio_annot.gene_aliases")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

CACHE_SCHEMA_VERSION = 1

EXPANSION_TOOL = [{
    "name": "expand_gene_aliases",
    "description": (
        "List the alternative names under which a gene/protein is published, for "
        "use in a PubMed title/abstract search."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "search_aliases": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Alternative names a paper would plausibly use in its title "
                    "or abstract INSTEAD of the official symbol — protein names, "
                    "common//colloquial names, and widely-used former symbols. "
                    "Order most-used first. Omit the official symbol itself."
                ),
            },
        },
        "required": ["search_aliases"],
    },
}]

_EXPANSION_SYSTEM_PROMPT = (
    "You are a biomedical terminology expert. Given a human gene symbol, its "
    "official description, and its NCBI alias list, return the additional names "
    "under which the gene or its protein product is actually published — protein "
    "names, enzyme/common names, and widely-used former symbols.\n\n"
    "These strings go directly into a PubMed title/abstract OR-clause, so "
    "precision matters more than coverage:\n"
    "- Include a name ONLY if it unambiguously refers to this gene. A name that "
    "also denotes an unrelated gene, a drug, a cell type, or a common English "
    "phrase will poison the search — omit it.\n"
    "- Do NOT include the official symbol (it is already searched), pure "
    "punctuation variants of names already listed, or generic descriptors like "
    "'transcription factor' or 'cell surface antigen'.\n"
    "- Prefer the forms authors actually write, e.g. 'B7-H3' for CD276, "
    "'GD2 synthase' for B4GALNT1, 'N-myc' for MYCN.\n"
    "Return an empty list rather than guessing."
)


def _gene_slug(gene: str) -> str:
    """Filesystem-safe slug for a gene symbol (cache filename stem)."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", gene.strip().upper()).strip("_")
    return slug or "gene"


def gene_aliases_cache_path(gene: str) -> Path:
    """Path to the auto-derived alias cache file for ``gene``.

    Reads ``GENE_ALIASES_CACHE_DIR`` via config (default ``refs/gene_aliases/``).
    """
    return Path(config.gene_aliases_cache_dir) / f"{_gene_slug(gene)}.json"


def load_cached_gene_aliases(gene: str) -> list[str] | None:
    """Load the cached alias list for ``gene``, or ``None``.

    Returns ``None`` when the cache is missing or malformed, so callers fall back
    to searching the bare symbol. The returned list excludes the symbol itself.
    """
    path = gene_aliases_cache_path(gene)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Ignoring malformed gene-alias cache %s: %s", path, exc)
        return None
    aliases = [str(a).strip() for a in data.get("aliases", []) if str(a).strip()]
    return aliases


def alias_resolution_summary(genes: list[str]) -> dict:
    """Classify how each gene's PubMed aliases resolved, for the run report.

    Returns ``{"resolved", "bare_symbol", "degraded", "degraded_genes",
    "partial_genes", "no_cache"}``. The distinction that matters:

      - ``bare_symbol`` — the gene has no aliases because every candidate was
        checked and genuinely never co-occurs. Expected and harmless.
      - ``degraded`` — the gene has no aliases but some checks *errored*, so names
        went unjudged. Its fetch precision is worse than a normal run's, and a
        ``REFRESH_GENE_ALIASES=true`` re-run would likely recover aliases.

    Both look like ``aliases: []`` in the cache; only ``provenance.check_failures``
    tells them apart. ``partial_genes`` are genes that *did* resolve aliases but
    still had failed checks — degraded too, just not fully.
    """
    summary = {
        "resolved": 0, "bare_symbol": 0, "degraded": 0,
        "degraded_genes": [], "partial_genes": [], "no_cache": 0,
    }
    for gene in genes:
        path = gene_aliases_cache_path(gene)
        if not path.is_file():
            summary["no_cache"] += 1
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            summary["no_cache"] += 1
            continue
        aliases = [a for a in data.get("aliases", []) if str(a).strip()]
        failures = data.get("provenance", {}).get("check_failures", []) or []
        if aliases:
            summary["resolved"] += 1
            if failures:
                summary["partial_genes"].append(gene)
        elif failures:
            summary["degraded"] += 1
            summary["degraded_genes"].append(gene)
        else:
            summary["bare_symbol"] += 1
    return summary


def _entrez_params() -> dict:
    """Common Entrez params: email (NCBI policy) and optional API key."""
    params: dict[str, str] = {}
    if config.ncbi_email:
        params["email"] = config.ncbi_email
    if config.ncbi_api_key:
        params["api_key"] = config.ncbi_api_key
    return params


@retry
async def _fetch_ncbi_aliases(gene: str) -> tuple[list[str], str]:
    """Return ``(otheraliases, description)`` from NCBI Gene for ``gene``.

    Resolves the symbol against the human gene index (``{gene}[sym] AND
    human[orgn]``) and reads the top hit's ESummary. Returns ``([], "")`` when the
    symbol does not resolve, so the caller can fall back to LLM-only expansion.
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        search = await client.get(ESEARCH_URL, params={
            "db": "gene",
            "term": f"{gene}[sym] AND human[orgn]",
            "retmode": "json",
            "retmax": "1",
            **_entrez_params(),
        })
        search.raise_for_status()
        idlist = search.json().get("esearchresult", {}).get("idlist", [])
        if not idlist:
            log.info("No NCBI Gene record for %s", gene)
            return [], ""

        summary = await client.get(ESUMMARY_URL, params={
            "db": "gene",
            "id": idlist[0],
            "retmode": "json",
            **_entrez_params(),
        })
        summary.raise_for_status()
        record = summary.json().get("result", {}).get(idlist[0], {})

    aliases = [a.strip() for a in str(record.get("otheraliases", "")).split(",")
               if a.strip()]
    description = str(record.get("description", "")).strip()
    log.info("NCBI aliases for %s: %s (desc=%r)", gene, aliases, description)
    return aliases, description


async def _llm_expand_aliases(
    gene: str, ncbi_aliases: list[str], description: str
) -> list[str]:
    """Expand a gene's publishable names via a forced-tool LLM call (temp 0).

    Returns ``[]`` on any failure so the caller falls back to the NCBI-only set.
    """
    user = (
        f"Gene symbol: {gene}\n"
        f"Official description: {description or '(unknown)'}\n"
        f"NCBI aliases: {', '.join(ncbi_aliases) or '(none)'}"
    )
    try:
        result, _usage = await call_tool(
            model=config.synonym_model,
            system_prompt=_EXPANSION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
            tools=EXPANSION_TOOL,
            tool_name="expand_gene_aliases",
            max_tokens=1024,
            label=f"gene_aliases[{gene}]",
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001 — never fail a run over alias expansion
        log.warning("LLM alias expansion failed for %s: %s", gene, exc)
        return []

    aliases = [str(a).strip() for a in result.get("search_aliases", []) if str(a).strip()]
    log.info("LLM aliases for %s: %s", gene, aliases)
    return aliases


@retry
async def _cooccurrence_count(client: httpx.AsyncClient, gene: str, alias: str) -> int:
    """Number of abstracts using ``alias`` and ``gene`` together in title/abstract.

    Carries ``@retry`` so a transient Entrez 429 backs off and retries instead of
    being mistaken for "this alias has no hits" — that misreading is what would
    otherwise sink real synonyms into tier 3 and float disease acronyms into
    tier 1.
    """
    resp = await client.get(ESEARCH_URL, params={
        "db": "pubmed",
        "term": f'"{alias}"[tiab] AND {gene}[tiab]',
        "retmax": "0",
        "retmode": "json",
        **_entrez_params(),
    })
    resp.raise_for_status()
    return int(resp.json()["esearchresult"]["count"])


async def _cooccurrence_counts(
    gene: str, candidates: list[str]
) -> tuple[dict[str, int], list[str]]:
    """Count co-occurrences with ``gene``; return ``(counts, failed_candidates)``.

    A real synonym is used *alongside* the official symbol somewhere in the
    literature (``"B7-H3"[tiab] AND CD276[tiab]`` has hits), whereas NCBI's
    associated-disease acronyms do not (``"MODED"[tiab] AND MYCN[tiab]`` has
    none). One retmax=0 ESearch per candidate.

    The count is retained rather than collapsed to a boolean so ``_merge_and_write``
    can rank within a tier by how established each name is. Only candidates with a
    non-zero count appear in ``counts``; absent means unvalidated.

    ``failed_candidates`` lists the ones whose check errored out. They are absent
    from ``counts`` and so get dropped, but for a different reason than a genuine
    zero — the caller persists them so a *degraded* derivation stays
    distinguishable from a gene that truly has no usable aliases.

    Checks run **sequentially**: ``ensure_gene_aliases`` already fans out across
    genes under ``semaphore_limit``, so issuing a gene's alias checks in parallel
    too would multiply into a burst that Entrez 429s. Serial-within-gene keeps
    global in-flight requests at ``semaphore_limit``.

    A check that still fails after retries leaves its candidate *unvalidated*
    rather than dropped, so a genuine outage degrades ordering instead of
    discarding real names — and it warns, because silently-degraded tiering is
    indistinguishable from a correct one in the cache file.
    """
    if not candidates:
        return {}, []

    counts: dict[str, int] = {}
    failures: list[str] = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        for alias in candidates:
            try:
                count = await _cooccurrence_count(client, gene, alias)
            except Exception as exc:  # noqa: BLE001 — degrade, don't drop
                failures.append(alias)
                log.debug("Co-occurrence check failed for %s/%s: %s", gene, alias, exc)
                continue
            if count > 0:
                counts[alias.strip().lower()] = count

    if failures:
        log.warning(
            "%d/%d co-occurrence checks failed for %s (%s); alias tiering for this "
            "gene is degraded — re-run with REFRESH_GENE_ALIASES=true to redo it.",
            len(failures), len(candidates), gene, failures,
        )
    return counts, failures


def _merge_and_write(
    gene: str,
    ncbi_aliases: list[str],
    description: str,
    llm_aliases: list[str],
    counts: dict[str, int],
    check_failures: list[str],
) -> list[str]:
    """Rank the surviving aliases into tiers, cap, and cache. Returns the list.

    A candidate that never co-occurs with the symbol is **dropped**, whatever its
    source. Its count is zero by definition, so adding it to the PubMed OR-clause
    cannot match anything — it would only consume a ``GENE_ALIAS_MAX`` slot. This
    clears out NCBI's associated-disease acronyms (MYCN carries FGLDS1/MODED/
    MPAPA/ODED — Feingold syndrome et al., not names for the gene), systematic
    designations no author writes (``bHLHe37`` has zero PubMed hits at all), and
    LLM names that don't correspond to real usage.

    What survives is ordered:

      1. NCBI aliases (incl. the official description) — authoritative *and*
         corroborated.
      2. LLM aliases — plausible names, confirmed to see real usage.

    Within each tier, aliases sort by co-occurrence count descending, so a name
    the literature actually uses outranks a rare one. This matters where mere
    co-occurrence can't discriminate: MYCN *causes* Feingold syndrome, so
    ``FGLDS1`` does co-occur (twice) and survives — but counting sinks it far
    below ``N-myc`` (231). Ties keep source order (the sort is stable).

    A gene may legitimately end up with no aliases; ``search_pmids`` then queries
    the bare symbol, exactly as it does for a gene with none to begin with. The
    symbol itself is excluded throughout — it is always searched separately.
    """
    def _dedupe(items, seen: set[str]) -> list[str]:
        out = []
        for item in items:
            low = item.strip().lower()
            if low and low not in seen:
                seen.add(low)
                out.append(item.strip())
        return out

    seen = {gene.strip().lower()}
    ncbi_pool = _dedupe([*ncbi_aliases, description], seen)
    llm_pool = _dedupe(llm_aliases, seen)

    def _by_count(items: list[str]) -> list[str]:
        # Stable: equal counts keep source order.
        return sorted(items, key=lambda a: -counts.get(a.lower(), 0))

    tier1 = _by_count([a for a in ncbi_pool if a.lower() in counts])
    tier2 = _by_count([a for a in llm_pool if a.lower() in counts])

    # Zero co-occurrence → cannot match anything in the OR-clause → drop.
    dropped = {a: "ncbi" for a in ncbi_pool if a.lower() not in counts}
    dropped |= {a: "llm" for a in llm_pool if a.lower() not in counts}

    tiers = {a: 1 for a in tier1} | {a: 2 for a in tier2}
    ordered = (tier1 + tier2)[: max(0, config.gene_alias_max)]
    trimmed = [a for a in tier1 + tier2 if a not in ordered]

    record = {
        "gene": gene,
        "aliases": ordered,
        "alias_tiers": {
            a: {"tier": tiers[a], "count": counts.get(a.lower(), 0)} for a in ordered
        },
        "provenance": {
            "ncbi": ncbi_aliases,
            "description": description,
            "llm": llm_aliases,
            "cooccurrence_counts": dict(sorted(
                counts.items(), key=lambda kv: -kv[1])),
            # Candidates with zero co-occurrence, kept for auditability so the
            # cache file explains why a name NCBI/the LLM offered isn't searched.
            "dropped_no_cooccurrence": dropped,
            "trimmed_by_cap": trimmed,
            # Candidates whose check errored. Non-empty means this gene's alias
            # set is *degraded* (some names went unjudged) rather than genuinely
            # small — without it the two are indistinguishable in this file.
            "check_failures": check_failures,
        },
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    path = gene_aliases_cache_path(gene)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    log.info(
        "Wrote %d aliases for %s → %s [%s]", len(ordered), gene, path,
        ", ".join(f"{a} (tier {tiers[a]}, n={counts.get(a.lower(), 0)})"
                  for a in ordered) or "none",
    )
    if trimmed:
        log.info("Aliases for %s trimmed by GENE_ALIAS_MAX=%d: %s",
                 gene, config.gene_alias_max, trimmed)
    if dropped:
        log.debug(
            "Aliases for %s dropped (no co-occurrence with symbol): %s",
            gene, ", ".join(f"{a} [{src}]" for a, src in dropped.items()),
        )
    if not ordered:
        log.info("No usable aliases for %s; querying the bare symbol.", gene)
    return ordered


async def _ensure_one(gene: str) -> list[str] | None:
    """Derive and cache aliases for a single gene, or ``None`` if skipped."""
    path = gene_aliases_cache_path(gene)
    if path.is_file() and not config.refresh_gene_aliases:
        log.info("Gene-alias cache present for %s (%s); reusing.", gene, path)
        return None

    log.info("Deriving aliases for %s (NCBI Gene + LLM)…", gene)
    try:
        ncbi_aliases, description = await _fetch_ncbi_aliases(gene)
    except Exception as exc:  # noqa: BLE001 — NCBI failure must not abort the run
        log.warning("NCBI Gene lookup failed for %s: %s", gene, exc)
        ncbi_aliases, description = [], ""

    llm_aliases = await _llm_expand_aliases(gene, ncbi_aliases, description)

    # Corroborate every candidate against real co-usage with the symbol; this is
    # what separates true synonyms from NCBI's associated-disease acronyms.
    # Dedupe (and drop the symbol) before checking: a candidate list straight from
    # the two sources repeats names and can echo the symbol itself, spending an
    # ESearch on the nonsensical `"MYCN"[tiab] AND MYCN[tiab]`.
    seen_c = {gene.strip().lower()}
    candidates: list[str] = []
    for a in [*ncbi_aliases, description, *llm_aliases]:
        low = a.strip().lower()
        if low and low not in seen_c:
            seen_c.add(low)
            candidates.append(a.strip())
    counts, failures = await _cooccurrence_counts(gene, candidates)

    return _merge_and_write(
        gene, ncbi_aliases, description, llm_aliases, counts, failures
    )


async def ensure_gene_aliases(genes: list[str]) -> None:
    """Populate the alias cache for every gene in ``genes`` (startup hook).

    No-ops when ``AUTO_GENE_ALIASES`` is disabled, and per gene when a cache file
    already exists (unless ``REFRESH_GENE_ALIASES`` forces regeneration).
    Concurrency is bounded by ``config.semaphore_limit`` to respect NCBI rate
    limits. Failures are contained per gene — a gene whose derivation raises is
    logged and skipped, leaving the rest of the run unaffected; ``search_pmids``
    then searches its bare symbol.
    """
    if not config.auto_gene_aliases:
        log.info("AUTO_GENE_ALIASES disabled; PubMed queries use bare gene symbols.")
        return

    semaphore = asyncio.Semaphore(config.semaphore_limit)

    async def _bounded(gene: str) -> None:
        async with semaphore:
            try:
                await _ensure_one(gene)
            except Exception as exc:  # noqa: BLE001 — one gene must not fail the run
                log.warning("Alias derivation failed for %s: %s", gene, exc)

    await asyncio.gather(*[_bounded(g) for g in genes])

"""Multi-source merge with LLM-assisted conflict resolution (CLAUDE.md Step 6).

Uses claude-sonnet-4-6 (cheaper than the extraction model) with the same
annotate_target tool to reconcile per-source annotations into one record, then
validates pathway names against the canonical Reactome reference set.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

from src.config import config
from src.extractor import ANNOTATION_TOOL
from src.llm import call_tool
from src.pathways import NON_CANONICAL_PREFIX, fuzzy_canonical, load_synonyms
from src.utils import CACHE_MIN_TOKENS, estimate_tokens, load_ref_set, validate_pmids

log = logging.getLogger("bio_annot.merger")

# Model and token budget are centralized in src.config (env-configurable).
MERGE_MODEL = config.merge_model
MAX_TOKENS = config.max_tokens

# Minimum rapidfuzz token_sort_ratio (0–100) for a pathway name to be accepted
# as a fuzzy match to a canonical Reactome name.
FUZZY_THRESHOLD = config.fuzzy_threshold

# Canonical Reactome reference used to validate the synonym map at import.
REACTOME_PATH = "refs/reactome_pathways.txt"

# Static merge system prompt. Per-gene context (gene symbol, source count, source
# records) lives entirely in the user message, so this prompt is identical on
# every call and forms a cacheable prefix together with the tool schema.
MERGE_SYSTEM_PROMPT = (
    "You are a biological annotation merge specialist. You reconcile annotation "
    "records from multiple sources into a single high-quality structured "
    "annotation, resolving conflicts by evidence strength and source agreement.\n\n"
    "You will receive several per-source annotation records for one gene (each a "
    "JSON object derived from PubMed, UniProt, or OpenTargets); the user message "
    "names the gene and the number of sources. You must emit exactly one merged "
    "record via the annotate_target tool.\n\n"
    "GENERAL RULES:\n"
    "- Only assert what is supported by at least one source.\n"
    "- Include a pathway only if two or more sources agree OR a single source "
    "rates confidence >= 0.85.\n"
    "- Union all interactors across sources; deduplicate by gene symbol.\n"
    "- Flag any pathway not found in the canonical Reactome list with the prefix "
    "'NON-CANONICAL: '.\n\n"
    "PATHWAY NAMING:\n"
    "Always use exact Reactome pathway names. Valid examples: Signaling by WNT, "
    "RAF/MAP kinase cascade, Transcriptional Regulation by TP53. Prefer the "
    "canonical name over informal shorthand whenever one exists.\n\n"
    "CONFLICT RESOLUTION BY FIELD:\n"
    "- functions: When sources disagree, prefer the more specific, mechanistically "
    "precise description. Source priority for function: UniProt > OpenTargets > "
    "PubMed. UniProt curation is authoritative for molecular function and "
    "subcellular localization; defer to it.\n"
    "- pathways: Source priority: Reactome > OpenTargets > PubMed. Prefer canonical "
    "Reactome names from the higher-priority source and drop informal pathway "
    "shorthand when a canonical name is available.\n"
    "- disease_associations: For conflicting disease roles (e.g. oncogene vs "
    "tumor_suppressor), do NOT pick one — note the context-dependence in the role "
    "field. Keep the highest evidence_strength supported across sources.\n"
    "- cellular_states: Union across sources; deduplicate semantically equivalent "
    "terms.\n"
    "- interactors: Union across all sources, gene symbols only.\n"
    "- druggability_notes: Concatenate complementary detail; prefer the source with "
    "concrete drug or binding-pocket information.\n\n"
    "CONFIDENCE MERGING:\n"
    "Set the final confidence to a weighted average of the source confidences, "
    "weighted by source reliability (curated UniProt and OpenTargets records weigh "
    "more than PubMed free-text extraction), then reduce it by 0.1 for each "
    "material conflict you had to resolve. Clamp the result to the range 0.0 to "
    "1.0. A material conflict is a direct disagreement on a substantive claim — a "
    "contradictory disease role, an incompatible molecular function, or a pathway "
    "asserted by one source and explicitly excluded by another — not a mere "
    "difference in how many items each source happened to list.\n\n"
    "DEDUPLICATION AND PHRASING:\n"
    "Merge semantically equivalent entries even when their wording differs (for "
    "example 'sequence-specific DNA-binding transcription factor' and 'transcription "
    "factor activity' describe the same function — keep the more precise one). "
    "Preserve canonical gene symbols (HGNC) and exact Reactome pathway names. Keep "
    "each list item a short phrase rather than a sentence, and cap functions at "
    "eight items, retaining the best-supported ones.\n\n"
    "OUTPUT REQUIREMENTS:\n"
    "Never introduce a fact that appears in none of the sources, and never drop a "
    "well-supported fact simply to shorten the record. The merged record must be "
    "strictly grounded in the supplied sources. Emit exactly one annotate_target "
    "tool call representing the reconciled record."
)


def _log_cache_prefix_size() -> None:
    """Confirm the static system+tools prefix clears the prompt-cache minimum.

    Logged once at import; an undersized prefix is a WARNING so it surfaces even
    before setup_logging configures handlers.
    """
    prefix = MERGE_SYSTEM_PROMPT + json.dumps(ANNOTATION_TOOL)
    sys_tokens = estimate_tokens(MERGE_SYSTEM_PROMPT)
    prefix_tokens = estimate_tokens(prefix)
    level = logging.INFO if prefix_tokens >= CACHE_MIN_TOKENS else logging.WARNING
    log.log(
        level,
        "merger system prompt ~%d tokens; system+tools cache prefix ~%d tokens "
        "(cache min %d)",
        sys_tokens,
        prefix_tokens,
        CACHE_MIN_TOKENS,
    )


_log_cache_prefix_size()


def _load_reactome_ref() -> set[str]:
    """Load the canonical Reactome name set used to validate synonyms at import.

    Best-effort: returns an empty set (validation then skipped) if the reference
    file is missing or unreadable, so importing the module never hard-fails.
    """
    try:
        return load_ref_set(REACTOME_PATH)
    except OSError as exc:
        log.warning("Could not load Reactome reference %s (%s)", REACTOME_PATH, exc)
        return set()


# Canonical Reactome reference and validated synonym map, loaded once at import.
# Pathway normalization, the synonym loader, and fuzzy resolution all live in
# src.pathways (shared with scripts/build_synonyms.py).
_REACTOME_REF = _load_reactome_ref()
_SYNONYMS = load_synonyms(_REACTOME_REF)


def _utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with a trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pathway_name(entry: Any) -> str:
    """Pathway name from an entry that is a plain string or a pathway object.

    The extractor's ``pathways`` field is now a list of ``{pathway,
    supporting_evidence}`` objects (grounded selection), while structured entries
    use ``{name, reactome_id}`` and legacy/merge output may still be bare strings.
    Normalize all three to the name string so the same flagging code handles any
    shape.
    """
    if isinstance(entry, dict):
        return str(entry.get("pathway") or entry.get("name") or "").strip()
    return str(entry).strip()


def _flag_noncanonical(pathways: list, reactome_ref: set[str]) -> list[str]:
    """Canonicalize pathway names; prefix unresolved ones with NON-CANONICAL:.

    Accepts entries as strings or ``{pathway,…}`` / ``{name,…}`` objects (see
    :func:`_pathway_name`). Each name is run through
    :func:`src.pathways.fuzzy_canonical`: exact/synonym/fuzzy hits are replaced
    with the exact Reactome string, everything else is prefixed
    ``NON-CANONICAL: ``. Idempotent — a name already carrying the prefix is checked
    on its bare form, never double-prefixed. Empty-named entries are skipped.
    """
    flagged: list[str] = []
    for pathway in pathways:
        name = _pathway_name(pathway)
        if not name:
            continue
        is_canonical, resolved, _method = fuzzy_canonical(
            name, reactome_ref, _SYNONYMS, FUZZY_THRESHOLD
        )
        flagged.append(resolved if is_canonical else NON_CANONICAL_PREFIX + resolved)
    return flagged


# Reactome stable identifier, e.g. R-HSA-525793. OpenTargets returns these
# alongside each pathway name, which is what makes the structured path trustworthy
# without any name matching.
_REACTOME_ID_RE = re.compile(r"^R-HSA-\d+$")

# GO identifier, e.g. GO:0007519 (always GO: + 7 zero-padded digits). UniProt
# cross-references GO with these; a biological-process term keyed by its GO ID is
# as trustworthy-by-identity as an OpenTargets Reactome-ID pathway.
_GO_ID_RE = re.compile(r"^GO:\d{7}$")

# Pathway provenance. A pathway is trustworthy when a structured source backs it
# with a stable ID (OpenTargets Reactome ID, or a UniProt GO biological-process ID)
# AND the literature we fetched corroborates it; the weaker cases are kept but
# distinguished so the network can be fed only the grounded ones.
PROVENANCE_STRUCTURED_SUPPORTED = "structured_supported"      # OT Reactome ID + literature quote
PROVENANCE_STRUCTURED_UNSUPPORTED = "structured_unsupported"  # OT Reactome ID, no literature support
PROVENANCE_GO_SUPPORTED = "go_supported"                      # UniProt GO-BP ID + literature quote
PROVENANCE_GO_UNSUPPORTED = "go_unsupported"                  # UniProt GO-BP ID, no literature support
PROVENANCE_LITERATURE_ONLY = "literature_only"               # named in text, absent from both


def structured_pathways_from_opentargets(ot_data: dict | None) -> list[dict]:
    """Reactome pathways taken straight from the OpenTargets payload.

    OpenTargets returns ``{pathway, pathwayId}`` with Reactome stable IDs, so
    these bypass the LLM extractor entirely — the same pattern as STRING PPI
    partners and the GTEx safety filter. Because each carries a stable ID, they
    are canonical by construction and are never fuzzy-matched or flagged
    ``NON-CANONICAL:``; identity is the ID, not the name. Returned as
    ``{name, reactome_id}``; provenance is assigned later by
    :func:`reconcile_pathways` once literature support is known.

    Entries without a well-formed ``R-HSA-<digits>`` ID are dropped rather than
    demoted — an ID-less entry offers no more assurance than an extracted name,
    and silently promoting one would defeat the point of the ID check.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for entry in (ot_data or {}).get("pathways") or []:
        name = str(entry.get("pathway", "")).strip()
        pathway_id = str(entry.get("pathwayId", "")).strip()
        if not name or not _REACTOME_ID_RE.match(pathway_id) or pathway_id in seen:
            continue
        seen.add(pathway_id)
        out.append({"name": name, "reactome_id": pathway_id})
    return out


def structured_pathways_from_uniprot(uniprot_data: dict | None) -> list[dict]:
    """Biological-process GO terms from a UniProt record as a structured source.

    UniProt cross-references GO with three aspects — P (biological process), C
    (cellular component), F (molecular function). Only the P terms describe
    processes/pathways, so those are taken and identified by GO ID: the same
    ID-not-name trust the OpenTargets Reactome path uses, so they bypass fuzzy
    canonicalization and are never flagged ``NON-CANONICAL:``. C and F aspects
    (localization / molecular function) are not pathways and are ignored.

    Returned as ``{name, go_id}``; provenance is assigned by
    :func:`reconcile_pathways` once literature support is known. Entries without a
    well-formed ``GO:#######`` ID, or with a duplicate ID, are dropped.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for term in (uniprot_data or {}).get("go_terms") or []:
        if str(term.get("aspect", "")).strip().upper() != "P":
            continue
        name = str(term.get("term", "")).strip()
        go_id = str(term.get("id", "")).strip()
        if not name or not _GO_ID_RE.match(go_id) or go_id in seen:
            continue
        seen.add(go_id)
        out.append({"name": name, "go_id": go_id})
    return out


def _index_literature_pathways(literature_pathways: list | None) -> tuple[dict, list]:
    """Index PubMed-selected pathways by normalized name → {name, evidence}.

    Preserves first-seen order and drops duplicates / empty names. Each entry is
    a ``{pathway, supporting_evidence}`` object from the grounded PubMed selection.
    """
    index: dict[str, dict] = {}
    order: list[str] = []
    for entry in literature_pathways or []:
        name = _pathway_name(entry)
        if not name:
            continue
        norm = name.lower()
        if norm in index:
            continue
        evidence = (
            str(entry.get("supporting_evidence", "")).strip()
            if isinstance(entry, dict) else ""
        )
        index[norm] = {"name": name, "evidence": evidence}
        order.append(norm)
    return index, order


def reconcile_pathways(
    merged: dict,
    ot_data: dict | None,
    uniprot_data: dict | None,
    literature_pathways: list | None,
    reactome_ref: set[str],
) -> dict:
    """Cross the two structured sources with the literature's selections.

    Two ID-keyed structured sources — OpenTargets (Reactome stable IDs) and UniProt
    GO biological-process terms (GO IDs) — are each crossed against the PubMed
    grounded selection. Every pathway lands in one of five buckets:

      * ``structured_supported``   — an OpenTargets Reactome-ID pathway the PubMed
        extraction also selected (with a supporting quote);
      * ``structured_unsupported`` — an OpenTargets Reactome-ID pathway the
        literature did not corroborate;
      * ``go_supported``           — a UniProt GO-BP term the literature selected;
      * ``go_unsupported``         — a UniProt GO-BP term the literature did not
        corroborate;
      * ``literature_only``        — a pathway the text named explicitly that is
        absent from both structured sets (canonicalized / NON-CANONICAL flagged,
        since it came from free text).

    OpenTargets is the primary structured source: a GO term whose name an
    OpenTargets Reactome pathway already covers is skipped (Reactome wins). Writes
    ``pathway_details`` (name, reactome_id, go_id, provenance, supporting_evidence)
    for all buckets, but the flat ``pathways`` list — consumed by network.py, the
    TSV, and the report — carries only the literature-grounded ones
    (``structured_supported``, ``go_supported``, ``literature_only``). The two
    ``*_unsupported`` buckets are retained for audit but withheld from scoring: a
    structured association the fetched literature never mentions is unverified by
    construction.
    """
    ot_structured = structured_pathways_from_opentargets(ot_data)
    go_structured = structured_pathways_from_uniprot(uniprot_data)
    lit_index, lit_order = _index_literature_pathways(literature_pathways)

    details: list[dict] = []
    covered: set[str] = set()  # normalized names already placed by a structured source

    # OpenTargets (Reactome ID) — primary structured source.
    for entry in ot_structured:
        norm = entry["name"].strip().lower()
        covered.add(norm)
        lit = lit_index.get(norm)
        details.append({
            "name": entry["name"],
            "reactome_id": entry["reactome_id"],
            "go_id": None,
            "provenance": (
                PROVENANCE_STRUCTURED_SUPPORTED if lit
                else PROVENANCE_STRUCTURED_UNSUPPORTED
            ),
            "supporting_evidence": lit["evidence"] if lit else "",
        })

    # UniProt GO biological process (GO ID) — second structured source. Skip a term
    # OpenTargets already covers by name so a pathway isn't double-listed.
    for entry in go_structured:
        norm = entry["name"].strip().lower()
        if norm in covered:
            continue
        covered.add(norm)
        lit = lit_index.get(norm)
        details.append({
            "name": entry["name"],
            "reactome_id": None,
            "go_id": entry["go_id"],
            "provenance": (
                PROVENANCE_GO_SUPPORTED if lit else PROVENANCE_GO_UNSUPPORTED
            ),
            "supporting_evidence": lit["evidence"] if lit else "",
        })

    # Literature-only: selected names matching neither structured source. These are
    # free-text names, so canonicalize / NON-CANONICAL-flag them (structured names
    # never are — they carry a stable ID).
    for norm in lit_order:
        if norm in covered:
            continue
        lit = lit_index[norm]
        details.append({
            "name": _flag_noncanonical([lit["name"]], reactome_ref)[0],
            "reactome_id": None,
            "go_id": None,
            "provenance": PROVENANCE_LITERATURE_ONLY,
            "supporting_evidence": lit["evidence"],
        })

    merged["pathway_details"] = details
    # Only literature-grounded pathways feed the network (dedup, order-preserving);
    # the two *_unsupported buckets stay in pathway_details but out of scoring.
    withheld = {PROVENANCE_STRUCTURED_UNSUPPORTED, PROVENANCE_GO_UNSUPPORTED}
    seen: set[str] = set()
    flat: list[str] = []
    for d in details:
        if d["provenance"] in withheld:
            continue
        key = d["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        flat.append(d["name"])
    merged["pathways"] = flat
    return merged


def _union_source_pmids(source_annotations: list[dict]) -> list[str]:
    """Union (validated, deduped, sorted) source_pmids across all sources."""
    pmids: set[str] = set()
    for source in source_annotations:
        pmids.update(validate_pmids(source.get("source_pmids", [])))
    return sorted(pmids)


async def merge_annotations(
    gene: str, source_annotations: list[dict[str, Any]], reactome_ref: set[str]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Reconcile per-source annotation records for a gene into one merged record.

    With a single source, returns it directly (validating pathway names) with no
    LLM call. With multiple sources, calls the merge model with the
    annotate_target tool forced. Returns ``(merged, usage)`` where ``usage`` is
    the merge call's token-usage dict, or ``None`` for the single-source path
    (no LLM call was made).
    """
    n = len(source_annotations)

    if n == 1:
        merged = dict(source_annotations[0])
        merged["pathways"] = _flag_noncanonical(
            merged.get("pathways", []), reactome_ref
        )
        merged["source_pmids"] = _union_source_pmids(source_annotations)
        merged["source_count"] = 1
        merged["merged_at"] = _utc_now_iso()
        return merged, None

    sources_block = json.dumps(source_annotations, indent=2)

    merged_input, usage = await call_tool(
        model=MERGE_MODEL,
        system_prompt=MERGE_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Gene: {gene} ({n} sources)\n\n{sources_block}",
            }
        ],
        tools=ANNOTATION_TOOL,
        tool_name="annotate_target",
        max_tokens=MAX_TOKENS,
        label=f"merge_annotations({gene}, {n} sources)",
        # Pin to 0 for run-to-run reproducibility: a re-merge (e.g. after a
        # cache-invalidating config change) must reconcile the same sources the
        # same way, so the merged pathway set / network doesn't drift.
        temperature=0.0,
    )
    merged = dict(merged_input)

    # Validate pathway names against the canonical Reactome reference.
    merged["pathways"] = _flag_noncanonical(merged.get("pathways", []), reactome_ref)
    # Propagate PMIDs: the merge tool schema has no source_pmids field, so union
    # them from the per-source records rather than relying on the model output.
    merged["source_pmids"] = _union_source_pmids(source_annotations)
    merged["source_count"] = n
    merged["merged_at"] = _utc_now_iso()
    return merged, usage

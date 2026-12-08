"""Deterministic claim provenance (V2 Phase 4A; design: docs/PHASE4_CLAIM_PROVENANCE.md).

Breaks an **existing** merged annotation record into claims and records, for each,
four separate things:

1. **Extraction provenance** (``lineage``): which per-source extraction(s) hold the
   item verbatim (after normalization), or which assembly input it was copied from.
2. **Merge lineage** (``merge``): how the merged record got it — carried verbatim
   from a gated extraction, absent from every extraction (reworded or introduced by
   the merge), or added after the merge by deterministic assembly.
3. **Source attribution** (``candidate_sources`` / ``attribution``): which individual
   source passages contain the claim text (or, for pathways, the extractor's quote).
   A match shows the text *occurs* in that source, nothing more.
4. **Scientific verification**: never done here. ``verification`` is always ``None``;
   verdicts belong to the Phase 5 critic.

Nothing here calls a model or the network, and nothing writes to the record: the
layer is a separate, separately versioned artifact (``claim_provenance.json``) and
cache layer (``outputs/cache/claims/``).

Evidence tiers (``evidence_tier`` on every candidate source):
  extraction_input           text the extractor was actually shown
  assembly_input             a snapshot value deterministic assembly copied into the
                             record (Reactome/GO IDs, CellxGene cell types)
  cached_metadata_not_shown  cached alongside, never shown to the extractor (PubMed
                             titles, OpenTargets known drugs); never counts as attribution
  later_acquired             evidence acquired after extraction (adaptive loop,
                             report-only sources); not searched in Phase 4A
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from src.cache.hashing import content_hash, stable_hash

CLAIM_SCHEMA = "claim_provenance/1"
# Bump when a matching or decomposition rule changes: every cached layer rebuilds.
CLAIM_RULES_VERSION = 1
CLAIMS_LAYER = "claims"

# The documented field scope (see the module and design-note §5.1).
CLAIM_FIELDS = ("functions", "cellular_states", "disease_associations", "interactors",
                "druggability_notes", "pathway_details")
EXCLUDED_FIELDS = {
    "pathways": "flat projection of pathway_details (its supported tiers); not separate claims",
    "tractability": "structured OpenTargets value, sourced by construction",
    "known_drugs": "structured OpenTargets value, sourced by construction",
    "string_interactors": "structured STRING value, sourced by construction",
    "safety_assessment": "deterministic GTEx computation",
    "cellxgene_expression": "deterministic CellxGene computation",
    "modality": "deterministic classification of tractability",
    "confidence": "model self-rating, not a claim about the gene",
    "source_count": "metadata", "source_pmids": "metadata (audited in source_material)",
    "evidence_status": "metadata", "gene_symbol": "identifier", "merged_at": "metadata",
    "report_only_namespaces": "cbioportal, depmap, chembl, clinical_trials, surface_evidence, "
                              "report_supplement: later-acquired, outside the Phase 4A pilot",
}
CELLXGENE_PREFIX = "CellxGene: "
EXTRACTION_SOURCES = ("pubmed", "uniprot", "opentargets")
NOT_ESTABLISHED = {
    "full_text": "not retrieved (abstracts only)",
    "go_evidence_codes": "absent from the UniProt snapshot; GO-derived items are not "
                         "classified as experimental or inferred",
    "opentargets_evidence_types": "absent from the OpenTargets snapshot (one overall score "
                                  "per association); no evidence-type breakdown",
    "evidence_type": "not classified in Phase 4A (no deterministic basis)",
}


# ── normalization and IDs ────────────────────────────────────────────────────

def normalize(text: Any) -> str:
    """NFKC, case-folded, every run of non-word characters (and ``_``) to one space."""
    t = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", t).split())


def claim_id(gene: str, field_name: str, text: str) -> str:
    """Stable ID: gene + field + a hash of the normalized claim text. Independent of
    list position, run, model and time, so Phase 5b labels survive reruns."""
    text_hash = hashlib.sha256(normalize(text).encode()).hexdigest()
    return "cl_" + stable_hash({"gene": gene.upper(), "field": field_name,
                                "text_sha256": text_hash}, 16)


def _phrase_regex(text: str) -> re.Pattern | None:
    tokens = normalize(text).split()
    if not tokens:
        return None
    return re.compile(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, tokens)) + r"(?!\w)",
                      re.IGNORECASE)


def find_phrase(text: str, haystack: str, window: int = 100) -> str | None:
    """The passage of ``haystack`` (±``window`` chars) where ``text`` occurs as a
    whole-word phrase (case- and punctuation-insensitive), or None."""
    rx = _phrase_regex(text)
    if rx is None or not haystack:
        return None
    m = rx.search(unicodedata.normalize("NFKC", haystack))
    if m is None:
        return None
    lo, hi = max(0, m.start() - window), min(len(haystack), m.end() + window)
    return ("…" if lo else "") + haystack[lo:hi] + ("…" if hi < len(haystack) else "")


def find_elided_quote(quote: str, haystack: str, window: int = 100) -> str | None:
    """For a quote the extractor stitched with an ellipsis: the passage around the
    first fragment when **every** fragment (of at least three words) occurs in this
    same text, else None. A quote without an ellipsis never matches here."""
    parts = [p for p in re.split(r"\.\.\.|…", quote or "") if len(normalize(p).split()) >= 3]
    if len(parts) < 2 or not all(find_phrase(p, haystack, 0) for p in parts):
        return None
    return find_phrase(parts[0], haystack, window)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+", text or "") if s.strip()]


# ── inputs ───────────────────────────────────────────────────────────────────

@dataclass
class Segment:
    """One addressable piece of source material."""
    source: str
    source_id: str
    text: str
    tier: str
    kind: str  # "literature" or "structured"


@dataclass
class ClaimInputs:
    """Everything a gene's claim layer depends on (all read from the run directory)."""
    gene: str
    record: dict
    snapshots: dict[str, dict]        # raw/<gene>_raw.json "sources"
    extractions: dict[str, dict]      # source -> {request_hash, result_hash, result, model, gated}
    merge: dict                       # {"mode", "request_hash", "sources"}
    shown_pubmed_text: str            # exactly what the PubMed extraction was shown
    unmapped_extractions: list[str] = field(default_factory=list)

    def key(self) -> str:
        """Cache key: provenance schema and rules, annotation content, extraction and
        merge identities, source snapshot hashes, the shown text and disease context."""
        snaps = {n: s.get("source_content_hash") for n, s in sorted(self.snapshots.items())}
        pubmed_query = (self.snapshots.get("pubmed") or {}).get("query") or {}
        return stable_hash({
            "schema": CLAIM_SCHEMA, "rules": CLAIM_RULES_VERSION, "gene": self.gene,
            "record": content_hash({f: self.record.get(f) for f in
                                    (*CLAIM_FIELDS, "source_pmids")}),
            "extractions": {s: (e["request_hash"], e["result_hash"], e["gated"])
                            for s, e in sorted(self.extractions.items())},
            "unmapped": sorted(self.unmapped_extractions),
            "merge": self.merge, "snapshots": snaps,
            "shown_pubmed_text": hashlib.sha256(self.shown_pubmed_text.encode()).hexdigest(),
            "disease_context": {"context": pubmed_query.get("disease_context"),
                                "query_terms": pubmed_query.get("query_terms")},
        })


def _data(snapshots: dict, name: str) -> dict:
    return (snapshots.get(name) or {}).get("data") or {}


def shown_pmids(shown_text: str) -> list[str]:
    return re.findall(r"^PMID:(\d+)$", shown_text, re.M)


def source_material(inputs: ClaimInputs) -> tuple[dict, list[Segment]]:
    """Per-gene audit of the source text, and every searchable segment."""
    pubmed = _data(inputs.snapshots, "pubmed")
    abstracts = {a["pmid"]: a for a in pubmed.get("abstracts") or []}
    shown = shown_pmids(inputs.shown_pubmed_text)
    cited = list(inputs.record.get("source_pmids") or [])
    segments: list[Segment] = []
    empty = []
    for pmid in shown:
        body = str((abstracts.get(pmid) or {}).get("abstract") or "")
        if body.strip():
            segments.append(Segment("pubmed", f"PMID:{pmid}", body, "extraction_input",
                                    "literature"))
        else:
            empty.append(f"PMID:{pmid}")
    for pmid, a in abstracts.items():
        if a.get("title"):
            segments.append(Segment("pubmed", f"PMID:{pmid}", str(a["title"]),
                                    "cached_metadata_not_shown", "literature"))
        if pmid not in shown and str(a.get("abstract") or "").strip():
            segments.append(Segment("pubmed", f"PMID:{pmid}", str(a["abstract"]),
                                    "cached_metadata_not_shown", "literature"))

    up = _data(inputs.snapshots, "uniprot")
    acc = f"UniProt:{up['accession']}" if up.get("accession") else None
    if acc:
        for text in [up.get("protein_name"), up.get("function_text"),
                     *(up.get("subcellular_locations") or []), *(up.get("keywords") or [])]:
            if text:
                segments.append(Segment("uniprot", acc, str(text), "extraction_input",
                                        "structured"))
        for t in up.get("go_terms") or []:
            if t.get("id") and t.get("term"):
                segments.append(Segment("uniprot", t["id"], t["term"], "extraction_input",
                                        "structured"))
    ot = _data(inputs.snapshots, "opentargets")
    ens = f"Ensembl:{ot['ensembl_id']}" if ot.get("ensembl_id") else None
    if ens:
        for text in [ot.get("approved_name"), *(ot.get("function_descriptions") or [])]:
            if text:
                segments.append(Segment("opentargets", ens, str(text), "extraction_input",
                                        "structured"))
        for p in ot.get("pathways") or []:
            if p.get("pathwayId"):
                segments.append(Segment("opentargets", p["pathwayId"], p.get("pathway", ""),
                                        "extraction_input", "structured"))
        for d in ot.get("disease_associations") or []:
            if d.get("id"):
                segments.append(Segment("opentargets", d["id"], d.get("name", ""),
                                        "extraction_input", "structured"))
        for d in ot.get("known_drugs") or []:
            name = d.get("name") or d.get("prefName") or ""
            ident = d.get("id") or d.get("drugId") or name
            if name:
                segments.append(Segment("opentargets", f"drug:{ident}", str(name),
                                        "cached_metadata_not_shown", "structured"))
    audit = {
        "pubmed": {
            "cited_in_record": len(cited),
            "shown_to_extractor": len(shown),
            "shown_with_empty_abstract": empty,
            "cited_without_abstract_record": [f"PMID:{p}" for p in cited if p not in abstracts],
            "cited_not_shown": [f"PMID:{p}" for p in cited if p not in shown],
            "titles_shown_to_extractor": False,
        },
        "uniprot_accession": acc, "opentargets_ensembl": ens,
        "unmapped_extractions": list(inputs.unmapped_extractions),
        "not_established": NOT_ESTABLISHED,
    }
    return audit, segments


# ── decomposition ────────────────────────────────────────────────────────────

def _items(record: dict, name: str) -> list[tuple[str, str, dict]]:
    """``(field_path, claim_text, attributes)`` for every item of one field."""
    value = record.get(name)
    if name == "druggability_notes":
        return [(f"druggability_notes#s{i}", s, {})
                for i, s in enumerate(split_sentences(value or ""))]
    out = []
    for i, item in enumerate(value or []):
        path = f"{name}[{i}]"
        if name == "disease_associations":
            out.append((path, f"{item.get('disease', '')} [role: {item.get('role', '')}]",
                        {"disease": item.get("disease"), "role": item.get("role"),
                         "evidence_strength": item.get("evidence_strength")}))
        elif name == "pathway_details":
            out.append((path, item.get("name", ""),
                        {k: item.get(k) for k in ("reactome_id", "go_id", "provenance",
                                                   "supporting_evidence")}))
        else:
            out.append((path, str(item), {}))
    return out


def decompose(gene: str, record: dict) -> list[dict]:
    """One claim per decomposable item; identical normalized texts in one field
    collapse into one claim that keeps every list index. Never drops an item."""
    claims: dict[str, dict] = {}
    for name in CLAIM_FIELDS:
        for path, text, attrs in _items(record, name):
            cid = claim_id(gene, name, text)
            c = claims.get(cid)
            if c is None:
                claims[cid] = {"claim_id": cid, "gene": gene, "field": name, "text": text,
                               "field_paths": [path], "attributes": attrs}
            else:
                c["field_paths"].append(path)
    return list(claims.values())


# ── lineage, merge lineage, attribution ──────────────────────────────────────

def _extraction_items(result: dict, name: str) -> list[str]:
    value = (result or {}).get(name)
    if name == "disease_associations":
        return [d.get("disease", "") for d in value or []]
    if name == "pathway_details":
        return [p.get("pathway", "") for p in (result or {}).get("pathways") or []]
    if name == "druggability_notes":
        return [value] if value else []
    return [str(v) for v in value or []]


def _lineage(claim: dict, inputs: ClaimInputs, assembly_ids: dict) -> tuple[dict, dict]:
    name, text = claim["field"], claim["text"]
    if name == "cellular_states" and text.startswith(CELLXGENE_PREFIX):
        return ({"status": "assembly", "extractions": [], "assembly_source": "cellxgene"},
                {"status": "added_after_merge"})
    if name == "pathway_details":
        a = claim["attributes"]
        sources = []
        if a.get("reactome_id"):
            sources.append("opentargets")
        if a.get("go_id"):
            sources.append("uniprot")
        matched = [s for s, e in inputs.extractions.items()
                   if normalize(text) in {normalize(x) for x in
                                          _extraction_items(e["result"], name)}]
        return ({"status": "assembly" if sources else
                 ("extraction_exact" if matched else "not_in_any_extraction"),
                 "extractions": matched, "assembly_source": sources or None},
                {"status": "assembled_after_merge",
                 "provenance_tier": a.get("provenance")})
    key = claim["attributes"].get("disease") if name == "disease_associations" else text
    matched = []
    for source, e in inputs.extractions.items():
        items = _extraction_items(e["result"], name)
        if name == "druggability_notes":
            hit = any(find_phrase(key, x, 0) for x in items)
        else:
            hit = normalize(key) in {normalize(x) for x in items}
        if hit:
            matched.append(source)
    gated = [s for s in matched if inputs.extractions[s]["gated"]]
    lineage = {"status": "extraction_exact" if matched else "not_in_any_extraction",
               "extractions": matched, "gated_extractions": gated}
    if matched and not gated:
        lineage["note"] = "matched only extractions that did not pass the confidence gate"
    if name == "disease_associations" and matched:
        lineage["roles_in_extractions"] = {
            s: sorted({d.get("role") for d in inputs.extractions[s]["result"].get(
                "disease_associations") or [] if normalize(d.get("disease")) == normalize(key)})
            for s in matched}
    merge = {"status": "carried_verbatim" if gated else
             ("not_in_merge_input" if matched else "reworded_or_introduced_by_merge")}
    return lineage, merge


def _attribute(claim: dict, lineage: dict, segments: list[Segment],
               assembly_ids: dict) -> tuple[list[dict], dict, list[dict]]:
    """Candidate sources, the attribution summary and any rejected IDs."""
    name, text, attrs = claim["field"], claim["text"], claim["attributes"]
    candidates: list[dict] = []
    rejected: list[dict] = []
    scope: set[str] | None = None

    def add(seg: Segment, method: str, excerpt: str) -> None:
        candidates.append({"source": seg.source, "source_id": seg.source_id,
                           "method": method, "evidence_tier": seg.tier, "kind": seg.kind,
                           "excerpt": excerpt,
                           "exact_segment": normalize(seg.text) == normalize(
                               attrs.get("disease") or text)})

    if name == "cellular_states" and text.startswith(CELLXGENE_PREFIX):
        cell = text[len(CELLXGENE_PREFIX):]
        if cell in assembly_ids["cellxgene"]:
            add(Segment("cellxgene", f"CellxGene:{cell}", cell, "assembly_input",
                        "structured"), "assembly_copy", cell)
        else:
            rejected.append({"source_id": f"CellxGene:{cell}",
                             "reason": "cell type not in the CellxGene snapshot"})
    elif name == "pathway_details":
        for key, pool, source in (("reactome_id", "reactome", "opentargets"),
                                  ("go_id", "go", "uniprot")):
            ident = attrs.get(key)
            if not ident:
                continue
            if ident in assembly_ids[pool]:
                add(Segment(source, ident, assembly_ids[pool][ident], "assembly_input",
                            "structured"), "structured_id", assembly_ids[pool][ident])
            else:
                rejected.append({"source_id": ident,
                                 "reason": f"not in the {source} snapshot"})
        quote = attrs.get("supporting_evidence") or ""
        if quote:
            pubmed = [seg for seg in segments if seg.source == "pubmed"]
            for seg in pubmed:
                ex = find_phrase(quote, seg.text)
                if ex:
                    add(seg, "quote_match", ex)
            if not any(c["method"] == "quote_match" for c in candidates):
                for seg in pubmed:
                    ex = find_elided_quote(quote, seg.text)
                    if ex:
                        add(seg, "quote_match_elided", ex)
    else:
        # What the merged record could have consumed: gated matching extractions,
        # else any matching extraction, else every extraction (merge-only claims).
        scope = (set(lineage.get("gated_extractions") or ()) or set(lineage["extractions"])
                 or set(EXTRACTION_SOURCES))
        needle = attrs.get("disease") or text
        for seg in segments:
            if seg.source not in scope and seg.tier != "cached_metadata_not_shown":
                continue
            ex = find_phrase(needle, seg.text)
            if ex:
                add(seg, "phrase_match", ex)

    counted = [c for c in candidates if c["evidence_tier"] in
               ("extraction_input", "assembly_input")]
    by_kind: dict[str, list[str]] = {}
    for c in counted:
        ids = by_kind.setdefault(c["kind"], [])
        if c["source_id"] not in ids:
            ids.append(c["source_id"])
    # The only deterministic tie-break: within one evidence kind, a single candidate
    # whose whole segment equals the claim text. Otherwise every candidate is kept.
    choice = {}
    for kind, ids in by_kind.items():
        exact = {c["source_id"] for c in counted if c["kind"] == kind and c["exact_segment"]}
        if len(ids) > 1 and len(exact) == 1:
            choice[kind] = {"source_id": exact.pop(),
                            "rule": "the only candidate whose whole segment equals the claim text"}
    if any(len(v) > 1 and k not in choice for k, v in by_kind.items()):
        status = "ambiguous"
    elif counted:
        status = "unique"
    elif lineage["status"] in ("extraction_exact", "assembly"):
        status = "lineage_only"
    else:
        status = "unresolved"
    if status in ("lineage_only", "unresolved") and scope == {"pubmed"} \
            and not any(s.source == "pubmed" and s.tier == "extraction_input"
                        for s in segments):
        status = "no_source_text"
    summary = {"status": status, "candidate_ids_by_kind": by_kind,
               "deterministic_choice": choice or None,
               "search_scope": sorted(scope) if scope is not None else None,
               "cached_metadata_matches": sorted({c["source_id"] for c in candidates
                                                  if c["evidence_tier"] ==
                                                  "cached_metadata_not_shown"})}
    return candidates, summary, rejected


def _assembly_ids(snapshots: dict) -> dict:
    ot, up, cx = (_data(snapshots, n) for n in ("opentargets", "uniprot", "cellxgene"))
    return {"reactome": {p["pathwayId"]: p.get("pathway", "")
                         for p in ot.get("pathways") or [] if p.get("pathwayId")},
            "go": {t["id"]: t.get("term", "") for t in up.get("go_terms") or [] if t.get("id")},
            "cellxgene": set(cx) if isinstance(cx, dict) else set()}


def build_claim_layer(inputs: ClaimInputs) -> dict:
    """The gene's claim-provenance layer. Deterministic; reads only ``inputs``."""
    audit, segments = source_material(inputs)
    ids = _assembly_ids(inputs.snapshots)
    claims = []
    for claim in decompose(inputs.gene, inputs.record):
        lineage, merge = _lineage(claim, inputs, ids)
        candidates, attribution, rejected = _attribute(claim, lineage, segments, ids)
        claims.append({**claim, "lineage": lineage, "merge": merge,
                       "candidate_sources": candidates, "attribution": attribution,
                       "rejected_source_ids": rejected, "verification": None})
    return {
        "provenance_schema": CLAIM_SCHEMA, "rules_version": CLAIM_RULES_VERSION,
        "gene": inputs.gene, "key": inputs.key(),
        "field_scope": list(CLAIM_FIELDS), "excluded_fields": EXCLUDED_FIELDS,
        "extraction_lineage": {s: {k: e[k] for k in ("request_hash", "result_hash",
                                                     "model", "confidence", "gated")}
                               for s, e in inputs.extractions.items()},
        "merge": inputs.merge, "source_material": audit,
        "verification": "not performed: Phase 4A records provenance only; verdicts are "
                        "the Phase 5 critic's",
        "claims": claims,
    }


def cached_claim_layer(policy, inputs: ClaimInputs) -> tuple[dict, bool]:
    """``(layer, cache_hit)``. Reads ``claims/<gene>_<key>.json`` when present and
    readable, else builds and writes it."""
    layer = policy.layer(CLAIMS_LAYER)
    key = inputs.key()
    if policy.can_read(CLAIMS_LAYER):
        hit = layer.read(inputs.gene, key)
        if hit is not None:
            return {k: v for k, v in hit.items() if k not in ("schema_version", "stored_at")}, True
    built = build_claim_layer(inputs)
    if policy.enabled:
        layer.write(inputs.gene, key, built)
    return built, False

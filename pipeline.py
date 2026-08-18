"""Main orchestrator (CLAUDE.md Step 8).

Fetches PubMed / UniProt / OpenTargets for each gene, extracts structured
annotations, merges them, enriches with STRING / GTEx / CellxGene, then builds
the target network and prioritized table.

The per-gene work is split into composable stages — fetch → extract → merge →
enrich — each a small async function taking ``(gene, …, config)``. ``run_gene``
chains them; ``main`` runs ``run_gene`` across all genes with a concurrency cap
and per-gene error isolation.

Run:  python pipeline.py
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from src.config import config, PipelineConfig
from src.utils import (
    setup_logging, load_gene_list, load_ref_set, load_disease_context,
    disease_terms_cache_path,
)
from src.disease_terms import ensure_disease_terms
from src.census_tissue import ensure_census_tissue
from src.gene_aliases import (
    alias_resolution_summary,
    ensure_gene_aliases,
    gene_aliases_cache_path,
    load_cached_gene_aliases,
)
from src.fetchers.pubmed import search_pmids, fetch_abstracts
from src.fetchers.uniprot import fetch_uniprot
from src.fetchers.opentargets import fetch_opentargets
from src.fetchers.string_db import fetch_string
from src.fetchers.cellxgene import fetch_cellxgene
from src.extractor import (
    extract_from_text,
    extract_from_uniprot,
    extract_from_opentargets,
)
from src.merger import (
    merge_annotations,
    reconcile_pathways,
    structured_pathways_from_opentargets,
    structured_pathways_from_uniprot,
)
from src.tractability import attach_tractability
from src.pathways import SYNONYMS_PATH
from src.filters.gtex_safety import assess_safety
from src.network import (
    build_target_network,
    compute_priority_scores,
    save_network,
    save_prioritized_tsv,
)

# Per-run output directory (timestamped; see PipelineConfig.run_dir). All of this
# run's artifacts live here so consecutive runs never overwrite each other. The
# resume cache (config.cache_dir) is intentionally NOT under here — it is shared
# across runs.
RUN_DIR = Path(config.run_dir)
ANNOTATIONS_JSONL = RUN_DIR / "annotations.jsonl"

# Canonical Reactome reference path — used both to load the name set and to
# fingerprint the file into the final-layer cache key.
REACTOME_REF_PATH = "refs/reactome_pathways.txt"

log = logging.getLogger("bio_annot.pipeline")

# Canonical Reactome reference, loaded once and cached. The merge stage needs it,
# but the stage signatures are (gene, …, config), so it is sourced here rather
# than threaded through every call.
_REACTOME_REF_CACHE: set[str] | None = None


def _reactome_ref() -> set[str]:
    """Lazily load and cache the canonical Reactome name set."""
    global _REACTOME_REF_CACHE
    if _REACTOME_REF_CACHE is None:
        _REACTOME_REF_CACHE = load_ref_set(REACTOME_REF_PATH)
    return _REACTOME_REF_CACHE


# Run-report box rendering. _BOX_WIDTH is the inner width between the ║ borders;
# _row pads/truncates content to exactly that width so every right border lines
# up, and _divider draws a horizontal rule with the given corner/junction chars.
_BOX_WIDTH = 54


def _divider(left: str = "╠", right: str = "╣") -> str:
    """A horizontal rule: ``left`` + box-width of ═ + ``right``."""
    return f"{left}{'═' * _BOX_WIDTH}{right}"


def _row(text: str = "") -> str:
    """A box row: content padded/truncated to the box width, framed by ║."""
    return f"║{text[:_BOX_WIDTH]:<{_BOX_WIDTH}}║"


def _update_latest_pointer(run_dir: Path) -> None:
    """Point ``outputs/latest`` at ``run_dir`` (best-effort).

    A relative symlink so the tree stays portable if moved. On platforms/filesystems
    where symlinks aren't available, fall back to writing the run-dir path into a
    plain ``outputs/latest.txt`` file rather than failing the run.
    """
    outputs_root = run_dir.parent.parent  # outputs/runs/<ts> → outputs
    link = outputs_root / "latest"
    target = run_dir.relative_to(outputs_root)  # e.g. runs/<ts>
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        log.warning("Could not create outputs/latest symlink (%s); writing latest.txt", exc)
        (outputs_root / "latest.txt").write_text(str(run_dir) + "\n")


def _log_progress(gene: str, status: str, done: int, total: int) -> None:
    """Emit one machine-readable per-gene progress line.

    ``status`` is one of running / done / cached / failed. The tqdm bar writes to
    stderr with carriage returns, which is awkward to parse; this goes through the
    normal log (stdout + pipeline.log) so any wrapper — the local web UI, a CI job,
    or someone reading the log by hand — can follow per-gene state.
    """
    log.info(
        "PROGRESS gene=%s status=%s done=%d total=%d", gene, status, done, total
    )


def _write_run_config(run_dir: Path, genes: list[str]) -> None:
    """Snapshot this run's effective configuration to ``run_config.json``.

    Written after the auto-derivation steps so it records *resolved* values (e.g.
    the census tissue set that ensure_census_tissue() chose), making a finished run
    self-describing instead of something you reconstruct from log lines and git
    history. Best-effort: a serialization problem must not fail the run.
    """
    try:
        payload = {
            "run_id": run_dir.name,
            "started_at": datetime.datetime.now().astimezone().isoformat(),
            "genes": genes,
            "prompt_version": EXTRACT_PROMPT_VERSION,
            "config": {
                # sets (disease_terms) aren't JSON-serializable; sort for stable diffs
                k: sorted(v) if isinstance(v, set) else v
                for k, v in asdict(config).items()
            },
        }
        (run_dir / "run_config.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001 — provenance artifact, not core output
        log.warning("Could not write run_config.json", exc_info=True)


@dataclass
class RunStats:
    """Aggregate run metrics: gene outcomes, LLM token usage, cost, runtime."""
    start_time: float = field(default_factory=perf_counter)
    genes_total: int = 0
    genes_succeeded: int = 0
    genes_failed: int = 0
    genes_cached: int = 0
    genes_remerged: int = 0
    cache_raw_pruned: int = 0
    cache_final_pruned: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_created_tokens: int = 0
    noncanonical_total: int = 0
    noncanonical_flagged: list[str] = field(default_factory=list)
    # Populated in main() from src.gene_aliases.alias_resolution_summary.
    alias_summary: dict = field(default_factory=dict)
    # Model names + prompt version, recorded so a later run-to-run comparison
    # reads them off the report instead of inferring them from config history.
    extraction_model: str = ""
    merge_model: str = ""
    prompt_version: str = ""

    def add_usage(self, usage: dict) -> None:
        self.llm_calls += 1
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.cache_read_tokens += usage.get(
            "cache_read_input_tokens", 0)
        self.cache_created_tokens += usage.get(
            "cache_creation_input_tokens", 0)

    @property
    def runtime_seconds(self) -> float:
        return perf_counter() - self.start_time

    @property
    def cache_hit_rate(self) -> float:
        if self.llm_calls == 0:
            return 0.0
        return self.cache_read_tokens / max(
            self.cache_read_tokens + self.cache_created_tokens, 1)

    @property
    def estimated_cost_usd(self) -> float:
        # Sonnet 4.6 pricing: $3/$15 per 1M in/out
        # Cache read: $0.30/1M, cache write: $3.75/1M
        input_cost = (self.input_tokens / 1_000_000) * 3.0
        output_cost = (self.output_tokens / 1_000_000) * 15.0
        cache_read_cost = (self.cache_read_tokens / 1_000_000) * 0.30
        cache_write_cost = (
            self.cache_created_tokens / 1_000_000) * 3.75
        return input_cost + output_cost + cache_read_cost + cache_write_cost

    def _alias_rows(self) -> list[str]:
        """Report rows for PubMed alias resolution, or [] when not derived.

        A gene falling back to its bare symbol is normal; a gene falling back
        because its co-occurrence checks *errored* means this run's fetch
        precision was degraded and a REFRESH_GENE_ALIASES re-run would likely do
        better. The cache file alone can't tell those apart at a glance, so the
        degraded case gets its own flagged line rather than being folded into the
        fallback count.
        """
        s = self.alias_summary
        if not s:
            return []
        rows = [
            _divider(),
            _row(" Gene Aliases"),
            _row(f"   Resolved:   {s['resolved']:<4}  Bare symbol: {s['bare_symbol']:<4}"),
        ]
        # Plain ASCII markers: the box is padded by character count, and glyphs
        # like "⚠" are East-Asian-Ambiguous width, so they render two columns wide
        # in some terminals and push the right border out of alignment.
        def _genes(names: list[str]) -> str:
            joined = ", ".join(names)
            return joined if len(joined) <= _BOX_WIDTH - 8 else \
                joined[:_BOX_WIDTH - 11] + "..."

        if s.get("degraded"):
            rows.append(_row(
                f"   !! DEGRADED: {s['degraded']:<4} check failure, not absence"))
            rows.append(_row(f"      {_genes(s['degraded_genes'])}"))
        if s.get("partial_genes"):
            rows.append(_row(
                f"   !  Partial:  {len(s['partial_genes']):<4} resolved, some checks failed"))
            rows.append(_row(f"      {_genes(s['partial_genes'])}"))
        if s.get("no_cache"):
            rows.append(_row(
                f"   No cache:   {s['no_cache']:<4} (auto-derivation off/skipped)"))
        if s.get("degraded") or s.get("partial_genes"):
            rows.append(_row("      -> retry: REFRESH_GENE_ALIASES=true"))
        return rows

    def _model_rows(self) -> list[str]:
        """Report rows naming the models that produced this run.

        Without these, comparing two runs means inferring the model from whatever
        ``.env`` happened to contain at the time — which is unrecoverable once
        ``.env`` changes, since it is untracked.
        """
        if not (self.extraction_model or self.merge_model):
            return []
        return [
            _divider(),
            _row(" Models"),
            _row(f"   Extraction: {self.extraction_model}"),
            _row(f"   Merge:      {self.merge_model}"),
            _row(f"   Prompt ver: {self.prompt_version}"),
        ]

    def print_report(self, annotations: dict) -> None:
        # Count NON-CANONICAL across all annotations
        for gene, ann in annotations.items():
            for p in ann.get("pathways", []):
                if p.startswith("NON-CANONICAL:"):
                    self.noncanonical_total += 1
                    self.noncanonical_flagged.append(
                        f"{gene}: {p[14:].strip()}")

        total_pathways = sum(
            len(ann.get("pathways", []))
            for ann in annotations.values()
        )
        nc_pct = self.noncanonical_total / max(total_pathways, 1) * 100

        mins = int(self.runtime_seconds // 60)
        secs = int(self.runtime_seconds % 60)

        # Cache-prune line is shown only when something was actually pruned, so a
        # clean run isn't cluttered.
        prune_rows = []
        if self.cache_raw_pruned or self.cache_final_pruned:
            prune_rows = [_row(
                f"   Cache pruned: {self.cache_raw_pruned} raw, "
                f"{self.cache_final_pruned} final"
            )]

        lines = [
            "",
            _divider("╔", "╗"),
            _row(f"{'BioAnnot Run Report':^{_BOX_WIDTH}}"),
            _divider(),
            _row(" Genes"),
            _row(f"   Total:      {self.genes_total:<4}  Succeeded: {self.genes_succeeded:<4}"),
            _row(f"   Failed:     {self.genes_failed:<4}  Cached:    {self.genes_cached:<4}"),
            _row(f"   Remerged:   {self.genes_remerged:<4} (raw-cache, no fetch/extract)"),
            *prune_rows,
            *self._alias_rows(),
            *self._model_rows(),
            _divider(),
            _row(" Pathway Quality"),
            _row(f"   NON-CANONICAL: {self.noncanonical_total}/{total_pathways} ({nc_pct:.1f}%)"),
            _divider(),
            _row(" LLM Usage"),
            _row(f"   Calls:      {self.llm_calls}"),
            _row(f"   Input:      {self.input_tokens:<8} tokens"),
            _row(f"   Output:     {self.output_tokens:<8} tokens"),
            _row(f"   Cache read: {self.cache_read_tokens:<8} tokens"),
            _row(f"   Cache hit:  {self.cache_hit_rate*100:.1f}%"),
            _row(f"   Est. cost:  ${self.estimated_cost_usd:.4f}"),
            _divider(),
            _row(f" Runtime: {mins}m {secs}s"),
            _divider("╚", "╝"),
        ]
        report = "\n".join(lines)
        log.info(report)
        print(report)


async def run_fetch_stage(gene: str, config: PipelineConfig) -> dict[str, Any]:
    """Fetch raw data from PubMed, UniProt, OpenTargets.

    Returns a dict with the assembled PubMed abstract text (plus its PMIDs) and
    the raw UniProt / OpenTargets records (``{}`` when a source has no entry).
    """
    pmids = await search_pmids(gene, config.pubmed_max_results)
    abstracts = await fetch_abstracts(pmids)
    pubmed_text = "\n\n".join(
        f"PMID:{a['pmid']}\n{a['abstract']}" for a in abstracts
    )
    up_data = await fetch_uniprot(gene)
    ot_data = await fetch_opentargets(gene)
    return {
        "pmids": pmids,
        "pubmed_text": pubmed_text,
        "uniprot": up_data,
        "opentargets": ot_data,
    }


async def run_extract_stage(
    gene: str, fetched: dict[str, Any], config: PipelineConfig
) -> tuple[list[dict], list[dict], list[dict]]:
    """Extract structured annotations from each source.

    Runs the LLM extractor over PubMed text, UniProt, and OpenTargets, persists
    the per-source extractions to ``{run_dir}/raw/{gene}_raw.json``, and returns
    ``(extractions, usages, literature_pathways)`` — every successful per-source
    extraction (**pre-confidence-filter**), the per-call token-usage dicts for
    stats accounting, and the PubMed grounded pathway selections. The confidence
    gate is applied later, at consumption in ``run_gene``, so the raw cache stores
    the unfiltered extractions and a ``CONFIDENCE_THRESHOLD`` change is honored by
    re-filtering on a re-merge rather than forcing re-extraction.

    Two ID-backed structured sources supply the candidate set for grounded
    selection (generation → selection): OpenTargets' Reactome pathways and UniProt
    GO biological-process terms. Offering both means the literature verifies the
    structured associations rather than the extractor inventing pathways from
    function-description prose.
    """
    usages: list[dict] = []

    up_data = fetched["uniprot"]
    ot_data = fetched["opentargets"]

    # ID-backed pathway names from both structured sources are the selection
    # candidates offered to the PubMed extractor (OpenTargets Reactome pathways +
    # UniProt GO biological-process terms), OpenTargets first and case-insensitively
    # deduped. An empty list (e.g. CD276, no OT pathways and no GO-BP terms)
    # restricts PubMed pathways to those the abstracts name outright.
    ot_candidates = [p["name"] for p in structured_pathways_from_opentargets(ot_data)]
    go_candidates = [p["name"] for p in structured_pathways_from_uniprot(up_data)]
    candidates: list[str] = []
    seen_cand: set[str] = set()
    for name in ot_candidates + go_candidates:
        if name.lower() in seen_cand:
            continue
        seen_cand.add(name.lower())
        candidates.append(name)

    pubmed_ann, pubmed_usage = await extract_from_text(
        gene, fetched["pubmed_text"], fetched["pmids"],
        pathway_candidates=candidates,
    )
    usages.append(pubmed_usage)
    # The PubMed selections (name + quote) drive pathway categorization downstream.
    # Captured here, independent of the confidence gate and the merge, so the
    # pathway record is deterministic given the raw cache.
    literature_pathways = pubmed_ann.get("pathways") or []

    uniprot_ann = None
    if up_data:
        uniprot_ann, uniprot_usage = await extract_from_uniprot(gene, up_data)
        usages.append(uniprot_usage)

    ot_ann = None
    if ot_data:
        ot_ann, ot_usage = await extract_from_opentargets(gene, ot_data)
        usages.append(ot_usage)

    # Persist the raw per-source LLM extractions for provenance/debugging.
    # (STRING partners are persisted with the merged record, not here.)
    raw_path = RUN_DIR / "raw" / f"{gene}_raw.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(
            {"pubmed": pubmed_ann, "uniprot": uniprot_ann, "opentargets": ot_ann},
            f,
            indent=2,
        )

    # Return every successful per-source extraction, unfiltered; run_gene applies
    # the confidence gate at consumption (see docstring).
    extractions = [a for a in [pubmed_ann, uniprot_ann, ot_ann] if a]
    return extractions, usages, literature_pathways


async def run_merge_stage(
    gene: str, extractions: list[dict], config: PipelineConfig
) -> tuple[dict | None, dict | None]:
    """Merge and resolve conflicts across sources.

    Returns ``(merged, usage)``. ``merged`` is ``None`` (a clean skip, logged)
    when no source cleared the confidence gate, so the gene is excluded from
    output without being treated as a failure. ``usage`` is the merge call's
    token-usage dict, or ``None`` when no LLM merge call was made (single source
    or no sources).
    """
    if not extractions:
        log.warning("No high-confidence sources for %s", gene)
        return None, None
    return await merge_annotations(gene, extractions, _reactome_ref())


async def run_enrich_stage(
    gene: str, merged: dict, config: PipelineConfig
) -> dict:
    """Enrich the merged record with STRING, GTEx, and CellxGene.

    Mutates and returns ``merged`` with ``string_interactors``,
    ``safety_assessment``, and (when enabled) ``cellxgene_expression`` plus
    measured cell types unioned into ``cellular_states``.
    """
    # STRING PPI partners (factual, not LLM-extracted) for the network builder.
    string_interactors = await fetch_string(gene)
    merged["string_interactors"] = string_interactors

    # GTEx normal-tissue safety assessment for the network scorer.
    safety = assess_safety(gene)
    merged["safety_assessment"] = safety
    if safety.get("safety_flag"):
        log.warning(
            "Safety flag for %s: high normal expression in %d sensitive tissues %s "
            "(max %.1f TPM)",
            gene,
            safety.get("tissue_count_above_threshold", 0),
            safety.get("high_expression_tissues", []),
            safety.get("max_tpm", 0.0),
        )

    # CellxGene Census single-cell expression — grounds cellular_states in
    # measured per-cell-type expression for the configured tissue.
    if config.enable_cellxgene:
        census_data = await fetch_cellxgene(gene)
        merged["cellxgene_expression"] = {
            "tissue": config.census_tissue,
            "census_version": config.census_version,
            "top_cell_types": [
                {"cell_type": k, "mean_expr": v}
                for k, v in list(census_data.items())[:10]
            ],
            "cell_type_count": len(census_data),
        }
        # Union the top 5 measured cell types into cellular_states (prefixed so
        # their provenance is distinguishable from LLM-extracted states), order-
        # preserving and deduped.
        top5 = [f"CellxGene: {ct}" for ct in list(census_data.keys())[:5]]
        merged["cellular_states"] = list(
            dict.fromkeys(merged.get("cellular_states", []) + top5)
        )

    return merged


# ── Two-layer resume cache ────────────────────────────────────────────────────
#
# The cache is split into two independent layers so that editing the pathway
# synonym map or the Reactome reference can refresh annotations WITHOUT paying for
# fetch + extract again:
#
#   Layer 1 — raw extraction cache   outputs/cache/raw/{gene}_{extract_key}.json
#       The unfiltered per-source extractions (the confidence gate is applied at
#       merge time, not here). Keyed by fetch + extract inputs ONLY (gene, disease
#       context, extraction model, PubMed depth, extraction-prompt version).
#       Excludes the synonym map, the Reactome reference, the confidence threshold,
#       and all merge/enrich params — so editing any of those never invalidates it.
#
#   Layer 2 — final enriched cache   outputs/cache/final/{gene}_{full_key}.json
#       The final enriched record (unchanged contents/schema). Keyed by the
#       extract_key PLUS the synonym-map and Reactome-reference file hashes and the
#       downstream config (confidence threshold, merge model, merge/enrich params)
#       — so editing any of those invalidates only this layer, and the raw layer
#       (hence fetch + extract) stays valid for a fetch/extract-free re-merge.
#
# Bump EXTRACT_PROMPT_VERSION whenever the extractor's prompt or output contract
# changes in a way that should invalidate cached raw extractions.
#   v2: extraction pinned to temperature=0 (src/extractor.py) — faithful, reproducible
#       decoding; invalidates v1 raw caches so extractions regenerate under temp=0.
#   v3: PubMed search switched to sort=relevance and a 50-deep pool sliced to the best
#       20 (src/fetchers/pubmed.py) — the fetched abstract set changes, so v2 raw caches
#       must regenerate against the new content.
#   v4: disease terms auto-derived from DISEASE_CONTEXT (MeSH + LLM, src/disease_terms.py)
#       and their fingerprint folded into make_extract_key — the PubMed query is now
#       driven by the resolved term set, so v3 raw caches regenerate against it.
#   v5: PubMed query gene-anchored on symbol + auto-derived aliases in [tiab]
#       (src/gene_aliases.py) and the generic "disease" catch-all dropped from the
#       primary OR-clause (src/utils.py) — the fetched abstract set is materially
#       more on-target, so v4 raw caches must regenerate against it.
#   v6: UniProt/OpenTargets extractions no longer receive the DISEASE_CONTEXT
#       suffix (src/extractor.py build_system_prompt(disease_focus=False)) — those
#       sources are disease-agnostic and were self-scoring 0.40-0.65 against the
#       0.65 gate, collapsing most genes to a single source. Their system prompt
#       changed, so v5 raw caches must regenerate.
#   v7: pathway extraction restricted to PubMed — UniProt/OpenTargets extractions
#       return no pathways (src/extractor.py _drop_extracted_pathways), and
#       OpenTargets' Reactome pathways are folded in structurally by ID instead
#       (src/merger.py attach_structured_pathways). The raw cache payload also
#       gained ot_pathways, so v6 entries must regenerate.
#   v8: fixes the v7 raw-cache payload, which stored ot_pathways already converted
#       to {name, reactome_id, provenance}; attach_structured_pathways re-converts
#       and found no {pathway, pathwayId} keys, so runs 20260723_205505/_210040
#       emitted zero structured pathways. v7 entries hold that bad shape and must
#       be invalidated, not just overwritten on the next cold fetch.
#   v9: PubMed pathway extraction switched from generation to grounded selection —
#       OpenTargets' Reactome-ID pathways are offered as candidates and the model
#       returns only the ones the abstracts support, each with a supporting_evidence
#       quote (src/extractor.py; ANNOTATION_TOOL pathways items are now objects).
#       The raw-cache payload gained literature_pathways, and reconcile_pathways
#       (src/merger.py) replaced attach_structured_pathways with a three-way
#       provenance (structured_supported / structured_unsupported / literature_only).
#       v8 entries lack literature_pathways and carry string-shaped pathways, so
#       they must regenerate.
#   v10: UniProt GO biological-process terms added as a second structured pathway
#        source (src/merger.py structured_pathways_from_uniprot), matched by GO ID.
#        Their names join the OpenTargets candidate set offered to PubMed grounded
#        selection, so the selection input — and thus the extraction — changes; the
#        raw-cache payload also gained uniprot_go. v9 entries lack it and were
#        selected against OT candidates only, so they must regenerate.
#   v11: OpenTargets tractability fetched and routed structurally into the merged
#        record (src/tractability.py), feeding the composite's druggability term.
#        The raw-cache payload gained the tractability buckets, so v10 entries lack
#        them; regenerate so a warm re-merge doesn't score druggability as absent.
#   v12: OpenTargets known drugs / clinical candidates fetched and routed
#        structurally (src/fetchers/opentargets.py drugAndClinicalCandidates) and
#        listed in the report. The raw-cache payload gained known_drugs, so v11
#        entries lack them and must regenerate.
EXTRACT_PROMPT_VERSION = "12"

RAW_CACHE_SUBDIR = "raw"
FINAL_CACHE_SUBDIR = "final"


# Memoize file fingerprints within a process: (path, mtime_ns, size) → digest.
# The synonym map and Reactome reference don't change mid-run, so each is read +
# hashed at most once even though make_full_key is called ~2x per gene. Keying on
# stat() means an edit (new mtime/size) still produces a fresh digest.
_FINGERPRINT_CACHE: dict[tuple, str] = {}


def _file_fingerprint(path) -> str:
    """A short content hash of a file, or "absent" if it does not exist.

    Used to fold the synonym map and Reactome reference into the final cache key
    so any edit to either file changes the key (and only the final layer's key).
    The content hash is computed once per (path, mtime, size) and cached, so the
    large Reactome file is not re-read on every key computation in a run.
    """
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return "absent"
    cache_key = (str(p), st.st_mtime_ns, st.st_size)
    digest = _FINGERPRINT_CACHE.get(cache_key)
    if digest is None:
        digest = hashlib.md5(p.read_bytes()).hexdigest()[:12]
        _FINGERPRINT_CACHE[cache_key] = digest
    return digest


def _disease_terms_fingerprint(context: str) -> str:
    """Content hash of the auto-derived disease-terms set for ``context``, or "absent".

    Folded into the raw extraction key so a ``REFRESH_DISEASE_TERMS`` run whose new
    term set changes the PubMed query invalidates cached extractions. Hashes ONLY
    ``pubmed_query_terms`` — the slice of the term set that shapes the raw fetch —
    so scoring-only synonym edits (an enrich-layer input) don't needlessly re-run
    fetch/extract, and the cache file's volatile ``generated_at`` timestamp is
    ignored (a re-derivation with an unchanged term set keeps the same key). Reads
    the cache file at ``disease_terms_cache_path(context)``; returns "absent" when
    no cache exists (manual DISEASE_TERMS or fallback path), leaving the key
    determined by ``disease_context`` alone.
    """
    path = disease_terms_cache_path(context)
    try:
        st = path.stat()
    except OSError:
        return "absent"
    cache_key = ("disease_terms", str(path), st.st_mtime_ns, st.st_size)
    digest = _FINGERPRINT_CACHE.get(cache_key)
    if digest is None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return "absent"
        query = [str(t).lower() for t in data.get("pubmed_query_terms", [])
                 if str(t).strip()]
        digest = hashlib.md5("|".join(query).encode()).hexdigest()[:12]
        _FINGERPRINT_CACHE[cache_key] = digest
    return digest


def _gene_alias_fingerprint(gene: str) -> str:
    """Content hash of the auto-derived PubMed aliases for ``gene``, or "absent".

    Folded into the raw extraction key because the alias set shapes the PubMed
    query (and therefore the fetched abstracts), so a ``REFRESH_GENE_ALIASES`` run
    that changes a gene's aliases invalidates its cached extraction. Hashes ONLY
    the ``aliases`` list, so the cache file's volatile ``generated_at`` timestamp
    is ignored — a re-derivation yielding the same aliases keeps the same key.
    Returns "absent" when no cache exists (AUTO_GENE_ALIASES off, or derivation
    skipped), leaving the key determined by the gene symbol alone.
    """
    path = gene_aliases_cache_path(gene)
    try:
        st = path.stat()
    except OSError:
        return "absent"
    cache_key = ("gene_aliases", str(path), st.st_mtime_ns, st.st_size)
    digest = _FINGERPRINT_CACHE.get(cache_key)
    if digest is None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return "absent"
        aliases = [str(a).lower() for a in data.get("aliases", []) if str(a).strip()]
        digest = hashlib.md5("|".join(aliases).encode()).hexdigest()[:12]
        _FINGERPRINT_CACHE[cache_key] = digest
    return digest


def make_extract_key(gene: str, config: PipelineConfig) -> str:
    """Cache key for the raw extraction layer (fetch + extract inputs only).

    Digests the gene, the disease context (which shapes the PubMed query and the
    extractor system prompt), the auto-derived disease-terms fingerprint (the
    resolved PubMed query terms, so a REFRESH_DISEASE_TERMS run with a changed term
    set invalidates cached extractions), the gene's auto-derived alias fingerprint
    (which shapes the gene half of that query), the extraction model, the PubMed
    candidate-pool depth and extract limit, the extractor's word-truncation budget,
    and the extraction-prompt version. Deliberately excludes the synonym map, the
    Reactome reference, and every merge/enrich parameter so synonym/reference edits
    leave the raw layer valid.

    DO NOT add the synonym-map or Reactome-reference hash here — those belong in
    ``make_full_key`` (the final layer). Folding them in would couple the two cache
    layers and silently break the fetch/extract-free re-merge after a synonym
    edit. (The disease-terms and gene-alias fingerprints ARE raw-layer inputs —
    both change the PubMed fetch — so they belong here, unlike those two.) The test
    ``tests/test_cache.py::test_extract_key_excludes_merge_and_enrich_params``
    guards this invariant.
    """
    components = "|".join([
        gene,
        config.disease_context,
        _disease_terms_fingerprint(config.disease_context),
        _gene_alias_fingerprint(gene),
        config.extraction_model,
        str(config.pubmed_max_results),
        str(config.pubmed_extract_limit),
        str(config.extraction_max_words),
        EXTRACT_PROMPT_VERSION,
    ])
    return hashlib.md5(components.encode()).hexdigest()[:12]


# Config fields that change the FINAL record given the same raw extractions, i.e.
# everything consumed downstream of extraction: the confidence gate (applied at
# merge time), the merge model, and every merge/enrich knob. Keep this in sync
# with run_gene's confidence filter + run_merge_stage + run_enrich_stage — adding
# a merge/enrich parameter means adding it here so the final cache invalidates
# when it changes. (The synonym-map and Reactome-reference file hashes are folded
# in separately, since they are file content rather than config fields.)
_FINAL_KEY_CONFIG_FIELDS = (
    "confidence_threshold",
    "merge_model",
    "census_tissue",
    "census_version",
    "enable_cellxgene",
    "string_min_score",
    "string_limit",
    "gtex_vital_tpm_threshold",
    "gtex_tpm_threshold",
    "gtex_tier2_min_tissues",
    "gtex_tier1_penalty",
    "gtex_tier2_penalty",
)


def make_full_key(gene: str, config: PipelineConfig) -> str:
    """Cache key for the final enriched layer (the whole chain).

    Builds on ``make_extract_key`` and adds everything that can change the final
    record given the same raw extractions: the synonym-map and Reactome-reference
    file fingerprints plus every field in ``_FINAL_KEY_CONFIG_FIELDS`` (confidence
    gate, merge model, and the merge/enrich params). Editing the synonym map or the
    Reactome reference changes only this key, never the extract key.
    """
    components = [
        make_extract_key(gene, config),
        _file_fingerprint(SYNONYMS_PATH),
        _file_fingerprint(REACTOME_REF_PATH),
    ]
    components += [str(getattr(config, field)) for field in _FINAL_KEY_CONFIG_FIELDS]
    return hashlib.md5("|".join(components).encode()).hexdigest()[:12]


# Backward-compatible alias: the historical single-cache key is the final-layer
# key. Existing callers and tests that import ``make_cache_key`` keep working.
make_cache_key = make_full_key


def _raw_cache_path(gene: str, config: PipelineConfig) -> Path:
    return (Path(config.cache_dir) / RAW_CACHE_SUBDIR
            / f"{gene}_{make_extract_key(gene, config)}.json")


def _final_cache_path(gene: str, config: PipelineConfig) -> Path:
    return (Path(config.cache_dir) / FINAL_CACHE_SUBDIR
            / f"{gene}_{make_full_key(gene, config)}.json")


def _load_cache_file(path: Path) -> dict | None:
    """Load a JSON cache file; treat a corrupt/unreadable one as a miss.

    A truncated file (a run interrupted mid-write, a full disk) must not wedge a
    gene forever: a decode/OS error logs a warning and returns None so the gene
    simply recomputes (and overwrites the bad file) instead of raising a
    non-retryable JSONDecodeError on every future run. Mirrors the guarded reads
    in src/pathways.py, src/fetchers/cellxgene.py, and scripts/build_synonyms.py.
    """
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Cache file %s is unreadable (%s); ignoring it", path, exc)
        return None


def read_cache(gene: str, config: PipelineConfig) -> dict | None:
    """Return a gene's final enriched record, or None on miss / disabled / force.

    Honors ENABLE_CACHE (off → no cache), FORCE_RERUN (recompute everything), and
    FORCE_REMERGE (recompute merge + enrich from the raw cache). All three cause a
    final-cache miss; the fresh result is still written back afterward.
    """
    if not config.enable_cache or config.force_rerun or config.force_remerge:
        return None
    path = _final_cache_path(gene, config)
    if path.exists():
        data = _load_cache_file(path)
        if data is not None:
            log.info("Gene %s: final-cache hit → skipping all stages", gene)
            return data
    return None


def write_cache(gene: str, config: PipelineConfig, result: dict) -> None:
    """Persist a gene's final enriched record (no-op if caching disabled)."""
    if not config.enable_cache:
        return
    path = _final_cache_path(gene, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=str))
    log.info("Gene %s: final result cached to %s", gene, path)


def read_raw_cache(
    gene: str, config: PipelineConfig
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], list[dict]] | None:
    """Return the cached structured fetch/extract outputs, or None on miss.

    Tuple order:
    ``(extractions, ot_pathways, literature_pathways, uniprot_go, tractability, known_drugs)``.

    Honors ENABLE_CACHE and FORCE_RERUN (which bypasses both layers). FORCE_REMERGE
    deliberately does NOT bypass this layer — that is what lets a re-merge skip
    re-fetching/re-extracting: the extractions are reused and only the confidence
    filter + merge + enrich rerun. Empty lists are a valid hit (the gene yielded no
    extraction at all).

    ``ot_pathways`` are OpenTargets' structured Reactome pathways (native
    ``{pathway, pathwayId}`` shape); ``uniprot_go`` are UniProt's GO terms (native
    ``{id, aspect, term}`` shape, all aspects — reconcile filters to P);
    ``literature_pathways`` are the PubMed grounded selections
    (``{pathway, supporting_evidence}``); ``tractability`` are OpenTargets'
    applicable tractability buckets (``{id, modality}``); ``known_drugs`` are
    OpenTargets' drugs/clinical candidates (``{id, name, drug_type, max_stage}``).
    All are *fetch/extract* outputs that bypass the LLM, so they belong in this
    layer — caching them keeps the re-merge path fetch-free while still reproducing
    the structured signals.
    """
    if not config.enable_cache or config.force_rerun:
        return None
    path = _raw_cache_path(gene, config)
    if path.exists():
        data = _load_cache_file(path)
        if data is not None:
            log.info("Gene %s: raw extraction cache hit", gene)
            return (
                data.get("extractions") or [],
                data.get("ot_pathways") or [],
                data.get("literature_pathways") or [],
                data.get("uniprot_go") or [],
                data.get("tractability") or [],
                data.get("known_drugs") or [],
            )
    return None


def write_raw_cache(
    gene: str,
    config: PipelineConfig,
    extractions: list[dict],
    ot_pathways: list[dict] | None = None,
    literature_pathways: list[dict] | None = None,
    uniprot_go: list[dict] | None = None,
    tractability: list[dict] | None = None,
    known_drugs: list[dict] | None = None,
) -> None:
    """Persist a gene's unfiltered extractions + structured fetch outputs (no-op if off)."""
    if not config.enable_cache:
        return
    path = _raw_cache_path(gene, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {
            "extractions": extractions,
            "ot_pathways": ot_pathways or [],
            "literature_pathways": literature_pathways or [],
            "uniprot_go": uniprot_go or [],
            "tractability": tractability or [],
            "known_drugs": known_drugs or [],
        },
        indent=2, default=str,
    ))
    log.info("Gene %s: raw extraction cached to %s", gene, path)


def prune_stale_cache(
    config: PipelineConfig, gene_list: list[str]
) -> tuple[int, int]:
    """Delete cache files whose keys no longer match the current config.

    Each synonym/config change writes a new-key file without removing the old
    one, so ``outputs/cache/`` accumulates files that will never be read again.
    For every gene this keeps only the file matching the current key in each
    layer (``extract_key`` for ``raw/``, ``full_key`` for ``final/``) and deletes
    the rest, matching files by the ``{gene}_`` filename prefix. Returns
    ``(raw_pruned, final_pruned)``. A no-op (returns ``(0, 0)``) when caching or
    pruning is disabled.
    """
    if not config.enable_cache or not config.prune_cache:
        return (0, 0)

    raw_dir = Path(config.cache_dir) / RAW_CACHE_SUBDIR
    final_dir = Path(config.cache_dir) / FINAL_CACHE_SUBDIR
    raw_pruned = final_pruned = 0

    for gene in gene_list:
        current_raw = _raw_cache_path(gene, config).name
        if raw_dir.is_dir():
            for f in raw_dir.glob(f"{gene}_*.json"):
                if f.name != current_raw:
                    log.debug("Pruning stale raw cache file: %s", f.name)
                    f.unlink()
                    raw_pruned += 1

        current_final = _final_cache_path(gene, config).name
        if final_dir.is_dir():
            for f in final_dir.glob(f"{gene}_*.json"):
                if f.name != current_final:
                    log.debug("Pruning stale final cache file: %s", f.name)
                    f.unlink()
                    final_pruned += 1

    return raw_pruned, final_pruned


async def run_gene(
    gene: str, config: PipelineConfig, stats: RunStats
) -> dict | None:
    """Run all stages for a single gene through the two-layer resume cache.

    Execution order:
      1. Final-cache (full_key) hit → return the cached record, no work done
         (counts in ``stats.genes_cached``).
      2. Raw-cache (extract_key) hit → skip fetch + extract and replay merge +
         enrich from the cached extractions, no fetch/extract API cost (counts in
         ``stats.genes_remerged``). This is the fetch/extract-free path a synonym
         edit or FORCE_REMERGE takes (the merge model still runs for multi-source
         genes).
      3. Miss on both → run fetch + extract, write the raw cache, then merge +
         enrich.

    Returns the enriched annotation, or ``None`` when no high-confidence source
    survived the merge gate.
    """
    # Layer 2 — final enriched cache: a hit short-circuits the whole chain.
    cached = read_cache(gene, config)
    if cached is not None:
        stats.genes_cached += 1
        # Marker so the progress bar can show "cached"; stripped in main() before
        # the record is written to final_annotations.json.
        cached["_from_cache"] = True
        return cached

    # Layer 1 — raw extraction cache: a hit replays merge + enrich with no
    # fetch/extract API calls (the fetch/extract-free re-merge path).
    cached_raw = read_raw_cache(gene, config)
    if cached_raw is not None:
        (extractions, ot_pathways, literature_pathways,
         uniprot_go, tractability, known_drugs) = cached_raw
        log.info(
            "Gene %s: raw-cache hit → replaying merge + enrich "
            "(no fetch/extract API calls)",
            gene,
        )
        stats.genes_remerged += 1
        full_chain = False
    else:
        full_chain = True
        fetched = await run_fetch_stage(gene, config)
        extractions, extract_usages, literature_pathways = await run_extract_stage(
            gene, fetched, config
        )
        for usage in extract_usages:
            stats.add_usage(usage)
        # The structured OpenTargets/UniProt fetch outputs bypass the LLM entirely;
        # cache them beside the extractions so a re-merge keeps them. Stored in
        # their native shapes — OpenTargets pathways {pathway, pathwayId} + UniProt
        # GO {id, aspect, term} (conversion is reconcile_pathways' job, and doing it
        # here too silently yielded zero structured pathways in run 20260723_205505),
        # OpenTargets tractability buckets {id, modality}, and known drugs.
        ot = fetched["opentargets"] or {}
        ot_pathways = ot.get("pathways") or []
        uniprot_go = (fetched["uniprot"] or {}).get("go_terms") or []
        tractability = ot.get("tractability") or []
        known_drugs = ot.get("known_drugs") or []
        write_raw_cache(
            gene, config, extractions, ot_pathways, literature_pathways,
            uniprot_go, tractability, known_drugs,
        )

    # Apply the confidence gate here (not at extract time) so the raw cache holds
    # the unfiltered extractions: a CONFIDENCE_THRESHOLD change invalidates the
    # final layer (via full_key) and is honored by re-filtering on a re-merge,
    # without re-extracting.
    sources = [
        a for a in extractions
        if a.get("confidence", 0) >= config.confidence_threshold
    ]

    merged, merge_usage = await run_merge_stage(gene, sources, config)
    if merged is None:
        return None
    if merge_usage:
        stats.add_usage(merge_usage)

    # Reconcile pathways deterministically, after the merge, so the merge LLM never
    # arbitrates them: cross both ID-backed structured sources (OpenTargets Reactome
    # pathways + UniProt GO-BP terms) with the PubMed grounded selections into the
    # supported / unsupported / literature_only buckets, feeding the network only
    # the literature-grounded ones.
    merged = reconcile_pathways(
        merged, {"pathways": ot_pathways}, {"go_terms": uniprot_go},
        literature_pathways, _reactome_ref(),
    )

    # Fold in OpenTargets' structured tractability (druggability), bypassing the
    # LLM. Kept distinct from the literature-mined druggability_notes; the network
    # scorer prefers this graded [0,1] signal, and the report shows them separately.
    merged = attach_tractability(merged, tractability)
    # OpenTargets known drugs & clinical candidates — actual therapies (distinct
    # from tractability potential). Display-only; the report lists them.
    merged["known_drugs"] = known_drugs

    enriched = await run_enrich_stage(gene, merged, config)

    # Count a "success" only for a gene that ran the full fetch+extract+merge+
    # enrich chain (both cache layers cold/bypassed). Cache hits (genes_cached)
    # and re-merges (genes_remerged) are tracked separately, so the outcome
    # buckets stay disjoint: Total = Succeeded + Cached + Remerged + Failed.
    if full_chain:
        stats.genes_succeeded += 1

    # Append the merged record to the run's annotations log, then cache it.
    with open(ANNOTATIONS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(enriched) + "\n")
    write_cache(gene, config, enriched)
    return enriched


# Transient transport-level errors worth retrying. Logic/data errors
# (ValueError, KeyError, …) are intentionally excluded so they fail fast.
RETRYABLE_ERRORS = (
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.ReadTimeout,
    asyncio.TimeoutError,
)


async def run_gene_with_retry(
    gene: str, config: PipelineConfig, stats: RunStats
) -> dict | None:
    """Run all stages for a gene with retry on transient errors.

    Up to 3 attempts with exponential backoff (2s, 4s) on transport errors;
    non-retryable errors propagate immediately.
    """
    for attempt in range(1, 4):  # 3 attempts
        try:
            return await run_gene(gene, config, stats)
        except RETRYABLE_ERRORS as e:
            if attempt == 3:
                log.error(
                    "Gene %s failed after 3 attempts: %s",
                    gene, e
                )
                raise
            wait = 2 ** attempt  # 2s, 4s
            log.warning(
                "Gene %s attempt %d failed (%s), retrying in %ds",
                gene, attempt, type(e).__name__, wait
            )
            await asyncio.sleep(wait)


async def main() -> None:
    (RUN_DIR / "raw").mkdir(parents=True, exist_ok=True)
    setup_logging(config.log_level, log_dir=RUN_DIR)
    # Point outputs/latest at this run so downstream tools (visualize_network.py,
    # etc.) can always find the most recent run's artifacts.
    _update_latest_pointer(RUN_DIR)
    log.info("Run output directory: %s", RUN_DIR)
    # Start each run with a fresh annotations log so re-runs don't accumulate.
    ANNOTATIONS_JSONL.unlink(missing_ok=True)

    # Pre-two-layer caches were flat files directly under cache_dir; they are not
    # read by the new raw/ + final/ layers. Warn so they can be cleaned up; this
    # run repopulates both layers as genes recompute.
    legacy = [p for p in Path(config.cache_dir).glob("*.json") if p.is_file()]
    if legacy:
        log.warning(
            "Found %d legacy flat cache file(s) in %s from before the two-layer "
            "cache; they are ignored. Delete them once raw/ and final/ are "
            "populated by this run.",
            len(legacy), config.cache_dir,
        )

    # Record the models explicitly: comparing two runs after the fact should never
    # require inferring which model produced them from config history. Runs before
    # this line was added (e.g. 20260717_123237) are unidentifiable for exactly
    # that reason.
    log.info(
        "Models: extraction=%s merge=%s (prompt version %s)",
        config.extraction_model, config.merge_model, EXTRACT_PROMPT_VERSION,
    )
    log.info("Running in disease context: %s", config.disease_context)
    # Auto-derive the disease synonym/search-term set from the single context
    # label (MeSH + LLM, cached) unless DISEASE_TERMS is set manually. Runs once;
    # a warm cache is a no-op. All downstream load_disease_context() reads are
    # then synchronous cache hits.
    await ensure_disease_terms(config.disease_context)
    log.info("Disease query terms: %s", load_disease_context()["pubmed_query_terms"])
    # Auto-derive the CellxGene tissue set from the same context (vocab + LLM,
    # cached), unless CENSUS_TISSUE is set manually. Sets config.census_tissue so
    # the fetcher and the final cache key both track the resolved set.
    await ensure_census_tissue(config.disease_context)
    log.info("Census tissue(s): %s", config.census_tissue)

    genes = load_gene_list(config.gene_list)
    log.info("Processing %d genes", len(genes))
    # Record the resolved configuration now that disease terms and census tissue
    # have been derived, so the snapshot reflects what this run actually used.
    _write_run_config(RUN_DIR, genes)
    # Auto-derive each gene's PubMed search aliases (NCBI Gene + LLM, cached) so
    # search_pmids can anchor on the symbol in [tiab] without losing the
    # literature published under a protein/common name (CD276 → "B7-H3"). Warm
    # caches are a no-op; search_pmids then reads them synchronously.
    await ensure_gene_aliases(genes)
    log.info(
        "Gene aliases: %s",
        {g: load_cached_gene_aliases(g) or [] for g in genes},
    )

    stats = RunStats()
    stats.genes_total = len(genes)
    stats.alias_summary = alias_resolution_summary(genes)
    stats.extraction_model = config.extraction_model
    stats.merge_model = config.merge_model
    stats.prompt_version = EXTRACT_PROMPT_VERSION

    # Process genes with a concurrency limit (respect API rate limits).
    sem = asyncio.Semaphore(config.semaphore_limit)

    pbar = tqdm(
        total=len(genes),
        desc="BioAnnot",
        unit="gene",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                   "[{elapsed}<{remaining}, {rate_fmt}]"
    )

    async def bounded_with_progress(gene: str) -> dict | None:
        async with sem:
            pbar.set_postfix(gene=gene, stage="running", refresh=True)
            _log_progress(gene, "running", pbar.n, len(genes))
            try:
                result = await run_gene_with_retry(gene, config, stats)
            except Exception:
                # Advance the bar on failure too — a stalled bar reads as a hang.
                # The exception still propagates; gather() collects it and the
                # error-isolation loop below excludes the gene from the output.
                pbar.set_postfix(gene=gene, stage="failed", refresh=True)
                pbar.update(1)
                _log_progress(gene, "failed", pbar.n, len(genes))
                raise
            status = "cached" if isinstance(result, dict) and \
                     result.get("_from_cache") else "done"
            pbar.set_postfix(gene=gene, stage=status, refresh=True)
            pbar.update(1)
            _log_progress(gene, status, pbar.n, len(genes))
            return result

    tasks = [bounded_with_progress(g) for g in genes]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    pbar.close()

    # Error isolation: one gene's failure (e.g. a ConnectTimeout) must not kill
    # the whole run — log it, exclude it, and keep the rest.
    final_annotations: dict = {}
    failed = []
    for gene, result in zip(genes, results):
        if isinstance(result, Exception):
            log.error("Gene %s failed: %s, skipping", gene, result)
            failed.append(gene)
            stats.genes_failed += 1
        elif result:
            # Strip the progress-bar cache marker so it never reaches output.
            # genes_succeeded is incremented inside run_gene (full-chain only);
            # cached/remerged genes are tracked by their own counters, so this
            # loop must NOT increment it again (keeps the buckets disjoint).
            result.pop("_from_cache", None)
            final_annotations[gene] = result
    if failed:
        log.warning("Failed genes (excluded from output): %s", failed)

    # Write final merged JSON
    final_json_path = RUN_DIR / "final_annotations.json"
    with open(final_json_path, "w", encoding="utf-8") as f:
        json.dump(final_annotations, f, indent=2)
    log.info(
        "Wrote %d annotations → %s", len(final_annotations), final_json_path
    )

    # Build network and prioritize
    G = build_target_network(final_annotations)
    save_network(G, str(RUN_DIR / "target_network.gpickle"))
    scores = compute_priority_scores(G, config.disease_context)
    save_prioritized_tsv(scores, str(RUN_DIR / "prioritized_targets.tsv"))
    log.info("Top 5 targets: %s", [s["gene"] for s in scores[:5]])

    # Build the report's supporting assets, then the self-contained HTML itself.
    # visualize_network.py (PNG plots) and export_cytoscape.py (network JSON) run
    # first so the HTML can embed them; each is best-effort — a failure logs a
    # warning and the report falls back to placeholder cards rather than crashing.
    # RUN_DIR pins both children to THIS run (a fresh process would mint a new
    # timestamp and read the wrong, empty run).
    report_env = {**os.environ, "RUN_DIR": str(RUN_DIR)}
    for script in ("visualize_network.py", "scripts/export_cytoscape.py"):
        try:
            result = subprocess.run(
                [sys.executable, script], check=False, env=report_env
            )
            if result.returncode != 0:
                log.warning(
                    "%s exited %d — report will use placeholders for its output",
                    script, result.returncode,
                )
        except Exception:  # noqa: BLE001 — asset build is best-effort
            log.warning("Could not run %s (report will use placeholders)", script)

    # Generate the self-contained HTML report (needs final_annotations.json and
    # prioritized_targets.tsv, written above). Isolated in try/except so a
    # rendering bug never fails an otherwise-complete run.
    try:
        from scripts.generate_report import generate_report

        report_path = generate_report(RUN_DIR)
        log.info("Wrote HTML report → %s", report_path)
    except Exception:  # noqa: BLE001 — report is a convenience artifact, not core
        log.exception("Failed to generate HTML report (run outputs are intact)")

    # Prune stale cache files (old keys left by prior synonym/config changes) so
    # the cache doesn't grow unbounded. Skipped on FORCE_RERUN (the whole cache is
    # being refreshed anyway). Runs BEFORE AUTO_UPDATE_SYNONYMS: that rewrite would
    # shift full_key, which must not retroactively mark this run's just-written
    # final files as stale and delete them.
    if not config.force_rerun:
        raw_pruned, final_pruned = prune_stale_cache(config, genes)
        stats.cache_raw_pruned = raw_pruned
        stats.cache_final_pruned = final_pruned
        if raw_pruned or final_pruned:
            log.info(
                "Pruned stale cache: %d raw, %d final", raw_pruned, final_pruned
            )

    # Optionally refresh the pathway synonym map from this run's NON-CANONICAL
    # names, so the next run's fuzzy canonicalization picks them up.
    if config.auto_update_synonyms:
        log.info("AUTO_UPDATE_SYNONYMS=true — updating refs/pathway_synonyms.json")
        # Pin the child to THIS run's directory: a fresh process would otherwise
        # mint a new run_dir timestamp and read the wrong (empty) run.
        subprocess.run(
            [sys.executable, "scripts/build_synonyms.py"],
            check=False,
            env={**os.environ, "RUN_DIR": str(RUN_DIR)},
        )

    # Run report: gene outcomes, pathway quality, LLM usage, cost, runtime.
    stats.print_report(final_annotations)


if __name__ == "__main__":
    asyncio.run(main())

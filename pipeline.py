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
from src.models import call_cost
from src.utils import (
    setup_logging, load_gene_list, load_ref_set, load_disease_context,
)
from src.disease_terms import ensure_disease_terms
from src.census_tissue import ensure_census_tissue
from src.gene_aliases import (
    alias_resolution_summary,
    ensure_gene_aliases,
    load_cached_gene_aliases,
)
from src.fetchers.pubmed import search_pmids, fetch_abstracts
from src.fetchers.uniprot import fetch_uniprot
from src.fetchers.opentargets import fetch_opentargets
from src.fetchers.string_db import fetch_string
from src.fetchers.cellxgene import fetch_cellxgene_stats, filter_stats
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
from src.llm import RefusalError, call_kind, usage_sink
from src.evidence import (
    envelope,
    classify_pubmed, classify_record, classify_string, classify_cellxgene,
    classify_tractability, has_failure, record_status,
)
from src.gene_identity import classify_identity, resolve_gene_identity, validated
from src.fetchers.cbioportal import fetch_panel_snapshot
from src.cbioportal import per_gene_frequency, run_panel_analysis
from src.fetchers.depmap import DepMapRelease, ensure_release, gene_dependency, parse_lineage_map
from src.fetchers.chembl import fetch_direct_target_evidence, fetch_related_antigen_evidence
from src.fetchers.clinicaltrials import fetch_trials
from src.fetchers.surface import (
    CSPA_SHA256, fetch_cspa, fetch_hpa, fetch_uniprot_topology, load_cspa_context,
)
from src.claims import CLAIM_RULES_VERSION, CLAIM_SCHEMA, ClaimInputs, cached_claim_layer
from src.surface import build_surface_evidence, interpret_surface_evidence
from src.modality import ESSENTIALITY_RELEVANCE, SPARSE_CHEMBL_NOTE, classify_modality
from src.orchestrator import RunBudget, investigate, make_action_runner
from src import discovery, scoring
from src.discovery import discover_targets_for_disease
from src.cache import assembly
from src.cache.fields import config_slice, recordable_config
from src.cache.hashing import file_fingerprint
from src.cache.layers import CachePolicy
from src.cache.llm_cache import (LLMCacheScope, RefusalNeedsReview, RequestRecorder,
                                 llm_cache_scope, recording)
from src.cache.sources import fetch_snapshot
from src.cache.store import CacheLayer, atomic_write_json
from src.network import (
    build_target_network,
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
    history. Only the allowlist in ``src/cache/fields.py`` is recorded, never the
    NCBI key or email. Best-effort: a serialization problem must not fail the run.
    """
    try:
        values = asdict(config)
        recorded = recordable_config(values)
        payload = {
            "run_id": run_dir.name,
            "started_at": datetime.datetime.now().astimezone().isoformat(),
            "genes": genes,
            "prompt_version": EXTRACT_PROMPT_VERSION,
            "config": {
                # sets (disease_terms) aren't JSON-serializable; sort for stable diffs
                k: sorted(v) if isinstance(v, set) else v
                for k, v in recorded.items()
            },
            # Names only: credentials and any unclassified field are never recorded.
            "omitted_fields": sorted(set(values) - set(recorded)),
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
    cache_pruned: int = 0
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
    # Calculated API cost: every billed call priced at the rates of the model
    # that served it (src/models.py), provider cache reads and writes at their
    # own rates. Fed by src.llm.usage_sink (add_call), so decisions,
    # broaden_literature, helper derivations, refused attempts and fallbacks
    # are all included. A call whose cost can't be calculated is counted, never
    # priced at $0: ``unpriced_calls`` (model missing from the price table) and
    # ``usage_missing_calls`` (response carried no usage data).
    cost_usd: float = 0.0
    unpriced_calls: int = 0
    usage_missing_calls: int = 0
    fallback_calls: int = 0
    # Billed responses that still raised (refusal, truncation, bad output).
    failed_billed_calls: int = 0
    # Requests answered from the local LLM cache: $0, not in llm_calls.
    replayed_calls: int = 0
    # Per call site (src.llm.call_kind): {"decide": {"calls": n, "cost_usd": x}}.
    by_kind: dict = field(default_factory=dict)

    def add_call(self, entry: dict) -> None:
        """``src.llm.usage_sink`` callback: one billed or replayed call."""
        if entry.get("replay"):
            self.replayed_calls += 1
            return
        if entry.get("outcome", "ok") != "ok":
            self.failed_billed_calls += 1
        before = self.cost_usd
        self.add_usage(entry.get("usage") or {}, entry.get("model", ""))
        kind = self.by_kind.setdefault(call_kind(entry.get("label", "")),
                                       {"calls": 0, "cost_usd": 0.0})
        kind["calls"] += 1
        kind["cost_usd"] += self.cost_usd - before

    def add_usage(self, usage: dict, model: str = "") -> None:
        """One billed call. ``model`` is the requested model, used when the
        usage dict doesn't name the serving model (older cached usage)."""
        self.llm_calls += 1
        if not ("input_tokens" in usage or "output_tokens" in usage):
            self.usage_missing_calls += 1
            return
        cost = call_cost(usage.get("model") or model, usage)
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd += cost
        if usage.get("fallback_from"):
            self.fallback_calls += 1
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
    def calculated_api_cost_usd(self) -> float:
        """Sum of per-call costs at each serving model's rates (src/models.py).
        Incomplete when ``cost_incomplete_calls`` is non-zero."""
        return self.cost_usd

    @property
    def cost_incomplete_calls(self) -> int:
        return self.unpriced_calls + self.usage_missing_calls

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
        if self.cache_pruned:
            prune_rows = [_row(f"   Cache pruned: {self.cache_pruned} expired files")]

        lines = [
            "",
            _divider("╔", "╗"),
            _row(f"{'BioAnnot Run Report':^{_BOX_WIDTH}}"),
            _divider(),
            _row(" Genes"),
            _row(f"   Total:      {self.genes_total:<4}  Succeeded: {self.genes_succeeded:<4}"),
            _row(f"   Failed:     {self.genes_failed:<4}  Cached:    {self.genes_cached:<4}"),
            _row(f"   Reassembled:{self.genes_remerged:<4} (cached sources + extraction)"),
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
            _row(f"   Calculated API cost: ${self.calculated_api_cost_usd:.4f}"),
            *([_row(f"   Cost incomplete: {self.unpriced_calls} unpriced, "
                    f"{self.usage_missing_calls} without usage")]
              if self.cost_incomplete_calls else []),
            *[_row(f"     {kind[:22]:<22} {v['calls']:>3} calls  ${v['cost_usd']:.4f}")
              for kind, v in sorted(self.by_kind.items())],
            *([_row(f"   Replayed:   {self.replayed_calls} from local cache ($0)")]
              if self.replayed_calls else []),
            *([_row(f"   Billed failures: {self.failed_billed_calls} (refused/truncated)")]
              if self.failed_billed_calls else []),
            *([_row(f"   Fallbacks:  {self.fallback_calls} declined → fallback model")]
              if self.fallback_calls else []),
            _divider(),
            _row(f" Runtime: {mins}m {secs}s"),
            _divider("╚", "╝"),
        ]
        report = "\n".join(lines)
        log.info(report)
        print(report)


# ── Per-gene stages over the five-layer cache (src/cache/) ────────────────────
#
#   sources/{source}  per-(source, gene) snapshots  — fetch_snapshot()
#   extract           one record per extraction LLM call (llm_request_hash)
#   merge             one record per merge LLM call (llm_request_hash)
#   final             per-gene assembly, served only if every recorded
#                     dependency is still fresh AND content-identical
#   (panels/          cohort-level snapshots — cBioPortal, Step 2)
#
# FORCE_RERUN bypasses every layer; FORCE_REFETCH_SOURCES only the snapshots
# (extraction/merge are reused when the re-fetched content is unchanged);
# FORCE_REMERGE only merge + assembly. See src/cache/layers.py:CachePolicy.
#
# Every run directory keeps the evidence each gene consumed
# (raw/{gene}_raw.json) — on a cache hit too — so the shared cache can be
# evicted by age without losing a past run's reproducibility.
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
#   v13: output protocol migrated from forced tool_choice + temperature=0 to
#        structured outputs (output_config.format) with no temperature
#        (src/llm.py) — decoding changed, so v12 extractions must regenerate.
#   v14: PubMed abstracts are selected in relevance order within the word budget
#        and then rendered sorted by PMID (pubmed_text), so a re-fetch that
#        returns the same papers in a different order gives an identical prompt.
EXTRACT_PROMPT_VERSION = "14"


def _fetch_pubmed(gene: str, cfg: PipelineConfig, identity: dict):
    async def run() -> dict:
        pmids = await search_pmids(gene, cfg.pubmed_max_results, cfg.pubmed_extract_limit)
        return {"pmids": pmids, "abstracts": await fetch_abstracts(pmids)}
    return run()


# Every per-gene source in one registry: (fetch coroutine factory, status
# classifier). A factory takes (gene, config, identity) — ``identity`` is the
# validated record from src/gene_identity.py ({} for the identity fetch
# itself). New sources plug in here and inherit caching + status handling.
SOURCE_SPECS: dict[str, tuple] = {
    "identity": (lambda gene, cfg, ids: resolve_gene_identity(gene), classify_identity),
    "pubmed": (_fetch_pubmed, classify_pubmed),
    "uniprot": (lambda gene, cfg, ids: fetch_uniprot(
        gene, accession=validated(ids, "uniprot_accession")), classify_record),
    "opentargets": (lambda gene, cfg, ids: fetch_opentargets(
        gene, ensembl_id=validated(ids, "ensembl_id")), classify_record),
    "string": (lambda gene, cfg, ids: fetch_string(
        gene, min_score=cfg.string_min_score, limit=cfg.string_limit), classify_string),
    "cellxgene": (lambda gene, cfg, ids: fetch_cellxgene_stats(gene, cfg.census_tissue),
                  classify_cellxgene),
}

# Which validated identity axis keys each source's lookup (part of its query key).
IDENTITY_AXIS = {"uniprot": "uniprot_accession", "opentargets": "ensembl_id",
                 "chembl": "uniprot_accession", "depmap": "entrez_id"}


def source_query(
    source: str, gene: str, cfg: PipelineConfig, identity: dict | None = None
) -> dict:
    """What a source snapshot is keyed on: its declared config fields, the
    validated identity cross-reference it looks up by, and — for PubMed — the
    resolved query terms and gene aliases that shape the search."""
    query = config_slice(cfg, f"source:{source}")
    if source in IDENTITY_AXIS:
        query["id"] = validated(identity, IDENTITY_AXIS[source])
    if source == "pubmed":
        query["query_terms"] = load_disease_context()["pubmed_query_terms"]
        query["aliases"] = load_cached_gene_aliases(gene) or []
    return query


async def snapshot_source(
    source: str, gene: str, cfg: PipelineConfig, policy: CachePolicy,
    identity: dict | None = None,
) -> dict:
    fetch, classify = SOURCE_SPECS[source]
    return await fetch_snapshot(
        policy, source, gene, source_query(source, gene, cfg, identity),
        lambda: fetch(gene, cfg, identity or {}), classify,
    )


async def run_fetch_stage(
    gene: str, cfg: PipelineConfig, policy: CachePolicy
) -> dict[str, dict]:
    """Resolve the gene's identity, then snapshot PubMed, UniProt and
    OpenTargets (concurrently) using its validated cross-references."""
    identity = await snapshot_source("identity", gene, cfg, policy)
    ids = identity["data"] or {}
    names = ("pubmed", "uniprot", "opentargets")
    records = await asyncio.gather(
        *(snapshot_source(n, gene, cfg, policy, ids) for n in names))
    return {"identity": identity, **dict(zip(names, records))}


def pubmed_text(abstracts: list[dict], max_words: int) -> str:
    """Render the abstracts that fit ``max_words`` as one stable prompt block.

    Selection runs in fetched (relevance) order and keeps whole abstracts while
    they fit the budget, so when space is short the most relevant papers win.
    The kept abstracts are then rendered **sorted by PMID**: PubMed's relevance
    order is not stable between requests (same papers, different order), and
    an order-only change would otherwise alter the prompt and miss the LLM
    cache. The first abstract is always kept even if it alone exceeds the
    budget; the extractor's word truncation then cuts it.
    """
    kept, used = [], 0
    for a in abstracts:
        words = 1 + len(str(a.get("abstract") or "").split())  # "PMID:x" + body
        if kept and used + words > max_words:
            break
        kept.append(a)
        used += words
    kept.sort(key=lambda a: int(a["pmid"]))
    return "\n\n".join(f"PMID:{a['pmid']}\n{a['abstract']}" for a in kept)


def pathway_candidates(up_data: dict, ot_data: dict) -> list[str]:
    """ID-backed pathway names offered to the PubMed extractor for grounded
    selection: OpenTargets Reactome first, then UniProt GO-BP, deduped
    case-insensitively. Empty → PubMed pathways only where abstracts name them."""
    names = ([p["name"] for p in structured_pathways_from_opentargets(ot_data)]
             + [p["name"] for p in structured_pathways_from_uniprot(up_data)])
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


async def _attempt(source: str, coro, statuses: dict) -> tuple[dict | None, dict | None]:
    """Await one extraction; a refusal marks that source ``refused`` and lets the
    gene continue on its other sources instead of failing outright."""
    try:
        return await coro
    except (RefusalError, RefusalNeedsReview) as exc:
        log.warning("%s extraction refused: %s", source, exc)
        statuses[source] = "refused"
        return None, None


def gate_sources(gene: str, extracted: ExtractResult, cfg: PipelineConfig) -> list[dict]:
    """Extractions that clear the confidence gate of the model that served them
    (``CONFIDENCE_THRESHOLD``, or a ``CONFIDENCE_THRESHOLD_BY_MODEL`` override).
    Shared by the live and batch paths so both gate identically."""
    kept = []
    for i, ann in enumerate(extracted.extractions):
        model = (extracted.models[i] if i < len(extracted.models)
                 else cfg.extraction_model)
        cutoff = cfg.confidence_threshold_for(model)
        if ann.get("confidence", 0) >= cutoff:
            kept.append(ann)
        else:
            log.info("%s: extraction %d below the gate (confidence %.2f < %.2f for %s)",
                     gene, i + 1, ann.get("confidence", 0), cutoff, model)
    return kept


@dataclass
class RunContext:
    """Run-level inputs shared by every gene (fetched once in main())."""
    panel: dict | None = None        # cBioPortal panel snapshot record
    panel_error: str = ""            # why the panel is missing, if it failed
    depmap: Any = None               # loaded DepMapRelease
    depmap_error: str = ""
    budget: RunBudget | None = None  # orchestrator's run-level call budget


async def _prepare_cbioportal(genes, cfg, policy, ctx: RunContext) -> None:
    identities = await asyncio.gather(
        *(snapshot_source("identity", g, cfg, policy) for g in genes))
    entrez = {g: validated(r["data"], "entrez_id") for g, r in zip(genes, identities)}
    profiles = [p.strip() for p in cfg.cbioportal_molecular_profiles.split(",") if p.strip()]
    try:
        ctx.panel = await fetch_snapshot(
            policy, "cbioportal", cfg.cbioportal_study,
            {"study": cfg.cbioportal_study, "profiles": profiles,
             "genes": sorted((g, e) for g, e in entrez.items())},
            lambda: fetch_panel_snapshot(cfg.cbioportal_study, entrez, profiles),
            lambda data: "ok" if data and data.get("samples") else "unavailable",
            layer_prefix="panels",
        )
    except Exception as exc:  # noqa: BLE001 — report-only source
        log.error("cBioPortal panel fetch failed (%s); continuing without it", exc)
        ctx.panel_error = str(exc)


async def _prepare_depmap(cfg, ctx: RunContext) -> None:
    """Download (once, under a lock) and load the pinned release — here, before
    any gene task exists, never lazily from concurrent tasks."""
    try:
        directory = await ensure_release(cfg.depmap_release, Path(cfg.depmap_dir))
        ctx.depmap = await asyncio.to_thread(DepMapRelease, directory, cfg.depmap_release)
    except Exception as exc:  # noqa: BLE001 — report-only source
        log.error("DepMap %s unavailable (%s); continuing without it",
                  cfg.depmap_release, exc)
        ctx.depmap_error = str(exc)


async def prepare_run_context(
    genes: list[str], cfg: PipelineConfig, policy: CachePolicy
) -> RunContext:
    """Fetch run-level data before per-gene processing: the cBioPortal panel
    (one call for the whole gene set) and the DepMap release. Failures are
    recorded, not raised — both are report-only and must not sink the run."""
    ctx = RunContext(budget=RunBudget(cfg.adaptive_run_budget_calls))
    if cfg.enable_cbioportal and cfg.cbioportal_study:
        await _prepare_cbioportal(genes, cfg, policy, ctx)
    if cfg.enable_depmap:
        await _prepare_depmap(cfg, ctx)
    return ctx


async def _report_source(
    record: dict, field_name: str, source: str, gene: str, query: dict, fetch, classify,
    policy: CachePolicy, shape=lambda data: data,
) -> dict | None:
    """Snapshot one report-only source and attach it as a status envelope; a
    failure is recorded as ``failed`` (so the assembly isn't cached) instead of
    failing the gene. Returns the snapshot, or None on failure."""
    try:
        snap = await fetch_snapshot(policy, source, gene, query, fetch, classify)
    except Exception as exc:  # noqa: BLE001 — report-only source
        log.warning("%s for %s failed: %s", source, gene, exc)
        record[field_name] = envelope("failed", None, str(exc)[:300])
        record_status(record, source, "failed")
        return None
    record[field_name] = envelope(snap["status"], shape(snap["data"]))
    record_status(record, source, snap["status"])
    return snap


def _found(key: str):
    """Classifier: ok when ``data[key]`` is non-empty, observed_zero when the
    source answered with none, unavailable when it had no record at all."""
    return lambda data: ("unavailable" if not data
                         else "ok" if data.get(key) else "observed_zero")


async def run_report_stage(
    gene: str, record: dict, cfg: PipelineConfig, policy: CachePolicy,
    identity: dict, context: RunContext,
) -> dict[str, dict]:
    """Attach the report-only sources (cBioPortal, DepMap, ChEMBL, trials).
    None of these fields is read by the scorer. Returns the snapshots consumed
    (assembly dependencies)."""
    used: dict[str, dict] = {}
    modality = record["modality"]["modality_class"]
    antigens = (identity or {}).get("related_antigens") or []

    if cfg.enable_cbioportal:
        panel = (context.panel or {}).get("data")
        entrez = validated(identity, "entrez_id")
        if panel is None:
            record["cbioportal"] = envelope("failed", None, context.panel_error)
            record_status(record, "cbioportal", "failed")
        elif entrez and panel["genes"].get(gene) is None:
            # The panel was built while this gene's identity check was failing
            # (e.g. an NCBI 429), so "unavailable" would be wrong — and cached.
            # Record a transient failure so the next run retries it.
            record["cbioportal"] = envelope(
                "failed", None, "cBioPortal panel was built without this gene's "
                "Entrez ID (identity check failed at panel time); retried next run")
            record_status(record, "cbioportal", "failed")
        else:
            # Per-gene summary keyed on study + profiles + this gene's Entrez ID
            # only — panel membership never changes this gene's key.
            snap = await _report_source(
                record, "cbioportal", "cbioportal_gene", gene,
                {"study": panel["study"], "profiles": panel["profiles"],
                 "entrez": panel["genes"].get(gene)},
                lambda: asyncio.sleep(0, result=per_gene_frequency(panel, gene)),
                lambda data: data["status"], policy,
                shape=lambda d: {**{k: v for k, v in d.items() if k != "status"},
                                 "study": panel["study"]},
            )
            used["cbioportal_gene"] = snap

    if cfg.enable_depmap:
        if context.depmap is None:
            record["depmap"] = envelope("failed", None, context.depmap_error)
            record_status(record, "depmap", "failed")
        else:
            labels = parse_lineage_map(cfg.depmap_lineage_map).get(
                cfg.disease_context.lower(), [])
            entrez = validated(identity, "entrez_id")
            used["depmap"] = await _report_source(
                record, "depmap", "depmap", gene,
                {**source_query("depmap", gene, cfg, identity), "lineages": labels},
                lambda: asyncio.sleep(0, result=gene_dependency(
                    context.depmap, int(entrez) if entrez else None, labels,
                    cfg.depmap_dependency_threshold)),
                lambda data: data["status"], policy,
                shape=lambda d: {**d, "modality_class": modality,
                                 "essentiality_relevance": ESSENTIALITY_RELEVANCE[modality]},
            )

    if cfg.enable_chembl:
        accession = validated(identity, "uniprot_accession")
        direct = await _report_source(
            record, "chembl", "chembl", gene, source_query("chembl", gene, cfg, identity),
            lambda: fetch_direct_target_evidence(
                accession, cfg.chembl_min_pchembl, cfg.chembl_min_assay_confidence),
            _found("records"), policy,
            shape=lambda d: {"direct_target_evidence": d,
                             "modality_class": modality,
                             "note": SPARSE_CHEMBL_NOTE.get(modality, "")},
        )
        used["chembl"] = direct
        if direct is not None and antigens:
            related = []
            for antigen in antigens:
                snap = await fetch_snapshot(
                    policy, "chembl_antigen", gene, {"antigen": antigen},
                    lambda a=antigen: fetch_related_antigen_evidence(a["antigen_chembl_id"]),
                    _found("drugs"))
                used[f"chembl_antigen:{antigen['antigen']}"] = snap
                related.append({"relationship": antigen, **snap["data"]})
            # Separate key; never counted as direct-target potency or tractability.
            record["chembl"]["data"]["related_antigen_evidence"] = related

    if cfg.enable_clinical_trials:
        terms = [gene] + (load_cached_gene_aliases(gene) or [])
        direct = await _report_source(
            record, "clinical_trials", "clinicaltrials", gene,
            {**source_query("clinicaltrials", gene, cfg), "terms": terms},
            lambda: fetch_trials(terms, cfg.disease_context, cfg.clinical_trials_max_results),
            _found("studies"), policy,
            shape=lambda d: {"direct_target_evidence": d},
        )
        used["clinicaltrials"] = direct
        if direct is not None and antigens:
            names = [a["antigen"] for a in antigens]
            snap = await fetch_snapshot(
                policy, "clinicaltrials_antigen", gene,
                {**source_query("clinicaltrials", gene, cfg), "terms": names},
                lambda: fetch_trials(names, cfg.disease_context,
                                     cfg.clinical_trials_max_results),
                _found("studies"))
            used["clinicaltrials_antigen"] = snap
            record["clinical_trials"]["data"]["related_antigen_evidence"] = {
                "relationships": antigens, **snap["data"]}

    if cfg.enable_surface_evidence:
        used.update(await run_surface_stage(gene, record, cfg, policy, identity, antigens))

    return {k: v for k, v in used.items() if v is not None}


# ── Claim provenance (V2 Phase 4A; src/claims.py, docs/PHASE4_CLAIM_PROVENANCE.md) ──

async def reconstruct_extraction_sources(gene: str, snapshots: dict,
                                         cfg: PipelineConfig) -> dict[str, str]:
    """``{llm_request_hash: source}`` for this gene's extraction calls.

    The cached extraction records carry neither their source nor their PMIDs (all
    three share the label ``extract_from_text(<gene>)``). The same code path that
    made them, :func:`run_extract_stage`, is re-run on the cached snapshots under a
    :class:`RequestRecorder` with the cache disabled: nothing is read or written and
    the recorder answers every call with a placeholder, so no model is called. The
    calls run in a fixed order (PubMed, then UniProt and OpenTargets when present),
    which names each recorded hash."""
    recorder = RequestRecorder()
    with recording(recorder):
        await run_extract_stage(gene, snapshots, cfg,
                                CachePolicy(root=Path(cfg.cache_dir), enabled=False))
    present = ["pubmed"] + [s for s in ("uniprot", "opentargets")
                            if (snapshots.get(s) or {}).get("data")]
    hashes = list(recorder.requests)
    if len(hashes) != len(present):
        raise ValueError(f"{gene}: rendered {len(hashes)} extraction requests for "
                         f"{len(present)} sources")
    return dict(zip(hashes, present))


async def claim_inputs(gene: str, record: dict, raw: dict, cfg: PipelineConfig) -> ClaimInputs:
    """A gene's claim-layer inputs from its run evidence (``raw/<gene>_raw.json``)."""
    snapshots = raw.get("sources") or {}
    mapping = await reconstruct_extraction_sources(gene, snapshots, cfg)
    extractions: dict[str, dict] = {}
    unmapped: list[str] = []
    for rec in raw.get("llm") or []:
        if not str(rec.get("label", "")).startswith("extract_from_text"):
            continue
        source = mapping.get(rec.get("llm_request_hash"))
        if source is None:
            unmapped.append(rec.get("llm_request_hash"))
            continue
        model = (rec.get("usage") or {}).get("model") or cfg.extraction_model
        confidence = (rec.get("result") or {}).get("confidence", 0)
        extractions[source] = {
            "request_hash": rec["llm_request_hash"], "result_hash": rec.get("llm_result_hash"),
            "result": rec.get("result") or {}, "model": model, "confidence": confidence,
            "gated": confidence >= cfg.confidence_threshold_for(model)}
    merges = [r for r in raw.get("llm") or []
              if str(r.get("label", "")).startswith("merge_annotations")]
    gated = sorted(s for s, e in extractions.items() if e["gated"])
    merge = {"mode": "llm_merge" if merges else
             ("single_source_passthrough" if len(gated) == 1 else "unknown"),
             "request_hash": merges[-1]["llm_request_hash"] if merges else None,
             "sources": gated}
    pubmed = (snapshots.get("pubmed") or {}).get("data") or {}
    return ClaimInputs(gene=gene, record=record, snapshots=snapshots,
                       extractions=extractions, merge=merge,
                       shown_pubmed_text=pubmed_text(pubmed.get("abstracts") or [],
                                                     cfg.extraction_max_words),
                       unmapped_extractions=unmapped)


async def run_claim_stage(run_dir: Path, cfg: PipelineConfig, policy: CachePolicy) -> dict:
    """Write ``<run_dir>/claim_provenance.json`` from the run's own artifacts.

    Reads ``final_annotations.json`` and ``raw/``; writes only the artifact and the
    ``claims`` cache layer. Returns ``{"genes", "cache_hits", "cache_misses"}``."""
    final = json.loads((run_dir / "final_annotations.json").read_text(encoding="utf-8"))
    genes: dict[str, dict] = {}
    hits = misses = 0
    for gene in sorted(final):
        raw_path = run_dir / "raw" / f"{gene}_raw.json"
        if not raw_path.is_file():
            genes[gene] = {"status": "failed", "reason": "no run evidence (raw/) for this gene"}
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        inputs = await claim_inputs(gene, final[gene], raw, cfg)
        layer, hit = cached_claim_layer(policy, inputs)
        hits, misses = hits + hit, misses + (not hit)
        genes[gene] = {"status": "ok", **layer}
    atomic_write_json(run_dir / "claim_provenance.json", {
        "provenance_schema": CLAIM_SCHEMA, "rules_version": CLAIM_RULES_VERSION,
        "run_id": run_dir.name, "report_only": True, "genes": genes})
    return {"genes": len(genes), "cache_hits": hits, "cache_misses": misses}


async def report_claim_provenance(run_dir: Path, cfg: PipelineConfig) -> dict | None:
    """The run's claim stage when ``ENABLE_CLAIM_PROVENANCE`` is on; else nothing
    runs and nothing is written. A failure never fails the run."""
    if not cfg.enable_claim_provenance:
        return None
    try:
        out = await run_claim_stage(run_dir, cfg, CachePolicy.from_config(cfg))
        log.info("Wrote claim provenance (%d genes; %d cached, %d built)",
                 out["genes"], out["cache_hits"], out["cache_misses"])
        return out
    except Exception:  # noqa: BLE001 — report-only artifact
        log.exception("Claim provenance failed (annotations and ranking are unaffected)")
        return None


# Which surface snapshots each surface field is built from: a failed snapshot
# marks its fields ``failed`` (retried next run), never ``unavailable``.
SURFACE_FIELD_SOURCES = {
    "membrane_localization": ("surface_uniprot", "surface_hpa"),
    "extracellular_accessibility": ("surface_uniprot",),
    "tissue_protein_expression": ("surface_hpa",),
    "verified_surface_expression": ("surface_cspa",),
}


async def run_surface_stage(
    gene: str, record: dict, cfg: PipelineConfig, policy: CachePolicy,
    identity: dict, antigens: list[dict],
) -> dict[str, dict]:
    """Phase 2 surface evidence: three deterministic snapshots (UniProt topology,
    HPA, CSPA) → ``record["surface_evidence"]``. Report-only; no LLM call."""
    accession = validated(identity, "uniprot_accession")
    ensembl = validated(identity, "ensembl_id")
    specs = {
        "surface_uniprot": ({"id": accession}, lambda: fetch_uniprot_topology(accession)),
        "surface_hpa": ({**config_slice(cfg, "source:surface_hpa"), "id": ensembl},
                        lambda: fetch_hpa(ensembl, cfg.hpa_release)),
        "surface_cspa": ({"id": accession, "sha256": CSPA_SHA256},
                         lambda: fetch_cspa(accession)),
    }
    snaps: dict[str, dict | None] = {}
    statuses: dict[str, str] = {}
    errors: dict[str, str] = {}
    for source, (query, fetch) in specs.items():
        try:
            snaps[source] = await fetch_snapshot(policy, source, gene, query, fetch,
                                                 classify_record)
            statuses[source] = snaps[source]["status"]
        except Exception as exc:  # noqa: BLE001 — report-only source
            log.warning("%s for %s failed: %s", source, gene, exc)
            snaps[source], errors[source] = None, str(exc)[:300]
            statuses[source] = "failed"
    data = {s: (snap or {}).get("data") or None for s, snap in snaps.items()}
    evidence = build_surface_evidence(
        gene, data["surface_uniprot"], data["surface_hpa"], data["surface_cspa"],
        load_cspa_context(), antigens)
    for name, sources in SURFACE_FIELD_SOURCES.items():
        failed = [s for s in sources if s in errors]
        if failed:
            evidence[name] = envelope("failed", evidence[name].get("data"), "; ".join(
                f"{s} fetch failed: {errors[s]}" for s in failed))
    # Statuses stay in this namespace — never in the scored evidence_status
    # (see src/evidence.py:REPORT_STATUS_NAMESPACES); has_failure reads them.
    evidence["source_status"] = statuses
    evidence["interpretation"] = interpret_surface_evidence(evidence)
    record["surface_evidence"] = evidence
    return {s: snap for s, snap in snaps.items() if snap is not None}


@dataclass
class ExtractResult:
    extractions: list[dict]
    usages: list[dict]
    literature_pathways: list[dict]
    llm_records: list[dict]
    statuses: dict[str, str]
    # Serving model per extraction (aligned with ``extractions``): the
    # confidence gate depends on which model rated the record. Missing
    # entries mean the configured extraction model.
    models: list[str] = field(default_factory=list)


async def run_extract_stage(
    gene: str, snapshots: dict[str, dict], cfg: PipelineConfig, policy: CachePolicy
) -> ExtractResult:
    """One extraction per source, each cached by its own llm_request_hash.

    Returns every successful extraction **pre-confidence-filter** (the gate is
    applied in run_gene, so a CONFIDENCE_THRESHOLD change re-filters without
    re-extracting) plus the PubMed grounded pathway selections.
    """
    statuses = {name: snap["status"] for name, snap in snapshots.items()}
    pubmed = snapshots["pubmed"]["data"] or {}
    up_data = snapshots["uniprot"]["data"] or {}
    ot_data = snapshots["opentargets"]["data"] or {}

    scope = LLMCacheScope(policy, "extract", gene, cfg.refusal_max_attempts)
    usages: list[dict] = []
    with llm_cache_scope(scope):
        pubmed_ann, usage = await _attempt("pubmed", extract_from_text(
            gene, pubmed_text(pubmed.get("abstracts") or [], cfg.extraction_max_words),
            pubmed.get("pmids") or [],
            pathway_candidates=pathway_candidates(up_data, ot_data),
        ), statuses)
        pairs = [(pubmed_ann, usage)]
        if up_data:
            pairs.append(await _attempt(
                "uniprot", extract_from_uniprot(gene, up_data), statuses))
        if ot_data:
            pairs.append(await _attempt(
                "opentargets", extract_from_opentargets(gene, ot_data), statuses))
    kept = [(a, u or {}) for a, u in pairs if a]

    return ExtractResult(
        extractions=[a for a, _ in kept],
        usages=[u for _, u in pairs if u],
        models=[u.get("model") or cfg.extraction_model for _, u in kept],
        # PubMed's selections drive pathway reconciliation regardless of whether
        # its record later clears the confidence gate.
        literature_pathways=(pubmed_ann or {}).get("pathways") or [],
        llm_records=scope.records,
        statuses=statuses,
    )


async def run_merge_stage(
    gene: str, extractions: list[dict], cfg: PipelineConfig, policy: CachePolicy
) -> tuple[dict | None, dict | None, list[dict]]:
    """Merge the gated extractions. Returns ``(merged, usage, llm_records)``;
    ``merged`` is None (clean skip) when no source cleared the gate. Only the
    merge LLM call is cached here — the deterministic post-processing in
    merge_annotations runs on every assembly, for one source or many."""
    if not extractions:
        log.warning("No high-confidence sources for %s", gene)
        return None, None, []
    scope = LLMCacheScope(policy, "merge", gene, cfg.refusal_max_attempts)
    with llm_cache_scope(scope):
        merged, usage = await merge_annotations(gene, extractions, _reactome_ref())
    return merged, usage, scope.records


async def run_enrich_stage(
    gene: str, merged: dict, cfg: PipelineConfig, policy: CachePolicy
) -> tuple[dict, dict[str, dict]]:
    """Fold STRING, GTEx and CellxGene into ``merged``; returns the record and the
    snapshots consumed. Statuses land in ``merged['evidence_status']``."""
    snapshots = {"string": await snapshot_source("string", gene, cfg, policy)}
    merged["string_interactors"] = snapshots["string"]["data"] or []
    record_status(merged, "string", snapshots["string"]["status"])

    safety = assess_safety(gene)
    merged["safety_assessment"] = safety
    record_status(merged, "gtex", safety.get("status", "ok"))
    if safety.get("safety_flag"):
        log.warning(
            "Safety flag for %s: high normal expression in %d sensitive tissues %s "
            "(max %.1f TPM)", gene, safety.get("tissue_count_above_threshold", 0),
            safety.get("high_expression_tissues", []), safety.get("max_tpm", 0.0),
        )

    if not cfg.enable_cellxgene:
        record_status(merged, "cellxgene", "skipped")
        return merged, snapshots

    snapshots["cellxgene"] = await snapshot_source("cellxgene", gene, cfg, policy)
    record_status(merged, "cellxgene", snapshots["cellxgene"]["status"])
    census = filter_stats(snapshots["cellxgene"]["data"] or {}, cfg.census_min_cells)
    merged["cellxgene_expression"] = {
        "tissue": cfg.census_tissue,
        "census_version": cfg.census_version,
        "top_cell_types": [{"cell_type": k, "mean_expr": v}
                           for k, v in list(census.items())[:10]],
        "cell_type_count": len(census),
    }
    # Top 5 measured cell types join cellular_states, prefixed for provenance.
    top5 = [f"CellxGene: {ct}" for ct in list(census)[:5]]
    merged["cellular_states"] = list(dict.fromkeys(merged.get("cellular_states", []) + top5))
    return merged, snapshots


def assemble(
    gene: str, merged: dict, snapshots: dict[str, dict], extracted: ExtractResult
) -> dict:
    """Deterministic assembly: pathway reconciliation, tractability, known drugs
    and per-source evidence statuses. No LLM call."""
    up_data = snapshots["uniprot"]["data"] or {}
    ot_data = snapshots["opentargets"]["data"] or {}
    merged = reconcile_pathways(
        merged, {"pathways": ot_data.get("pathways") or []},
        {"go_terms": up_data.get("go_terms") or []},
        extracted.literature_pathways, _reactome_ref(),
    )
    buckets = ot_data.get("tractability") or []
    merged = attach_tractability(merged, buckets)
    merged["known_drugs"] = ot_data.get("known_drugs") or []
    for source, status in extracted.statuses.items():
        record_status(merged, source, status)
    record_status(merged, "tractability",
                  classify_tractability(buckets, target_found=bool(ot_data)))
    # The target's own modality, from its own tractability (never a related
    # antigen's) — qualifies report-only evidence; Step 6 conditions on it.
    merged["modality"] = classify_modality(merged["tractability"])
    return merged


def assembly_fingerprints(gene: str) -> dict:
    """Reference-file content folded into the assembly keys (synonym map and
    Reactome reference) — editing either re-assembles without re-extracting."""
    return {
        "reactome": file_fingerprint(REACTOME_REF_PATH),
        "synonyms": file_fingerprint(SYNONYMS_PATH),
    }


def assembly_lookup_key(gene: str, cfg: PipelineConfig) -> str:
    return assembly.lookup_key(
        gene, cfg,
        {**assembly_fingerprints(gene),
         "pubmed_query": source_query("pubmed", gene, cfg)},
        {"prompt": EXTRACT_PROMPT_VERSION},
    )


def write_run_evidence(gene: str, payload: dict) -> None:
    """Retain what this gene consumed inside the run directory (atomic)."""
    atomic_write_json(RUN_DIR / "raw" / f"{gene}_raw.json", {"gene": gene, **payload})


def _evidence_from_records(records: list[dict]) -> dict:
    sources = {r["source"]: r for r in records if "source" in r}
    llm = [r for r in records if "llm_request_hash" in r]
    return {"sources": sources, "llm": llm}


def prune_cache(cfg: PipelineConfig) -> int:
    """Age-based eviction across every layer (and the legacy raw/ directory).
    A no-op when caching or pruning is disabled. Returns files deleted."""
    if not cfg.enable_cache or not cfg.prune_cache:
        return 0
    root = Path(cfg.cache_dir)
    names = ["extract", "merge", "final", "decisions", "manifests", "raw"]
    for group in ("sources", "panels"):
        if (root / group).is_dir():
            names += [f"{group}/{d.name}" for d in (root / group).iterdir() if d.is_dir()]
    return sum(CacheLayer(root, n).prune(cfg.cache_max_age_days) for n in names)


async def run_gene(
    gene: str, config: PipelineConfig, stats: RunStats,
    context: RunContext | None = None,
) -> dict | None:
    """Run all stages for one gene through the five-layer cache.

      1. Assembly hit (all dependencies fresh + identical) → return it; the
         consumed evidence is still copied into this run's directory
         (``stats.genes_cached``).
      2. Otherwise walk down: snapshots → extraction → merge → assembly, each
         layer serving what it can. A gene whose sources and extractions all
         came from cache counts as ``genes_remerged``; one that fetched or
         extracted anything live counts as ``genes_succeeded``.

    A record with any ``failed`` evidence is returned but NOT cached, so a
    transient failure (e.g. a GTEx download) is retried next run instead of
    being frozen in. Returns None when no source cleared the confidence gate.
    """
    policy = CachePolicy.from_config(config)
    key = assembly_lookup_key(gene, config)

    hit = assembly.read(policy, gene, key)
    if hit is not None:
        record, dep_records = hit
        log.info("Gene %s: assembly-cache hit → skipping all stages", gene)
        write_run_evidence(gene, {"from_cache": True, "assembly_lookup_key": key,
                                  **_evidence_from_records(dep_records)})
        stats.genes_cached += 1
        await maybe_investigate(gene, record, config, policy, context)
        record["_from_cache"] = True  # progress marker, stripped in main()
        return record

    snapshots = await run_fetch_stage(gene, config, policy)
    # LLM usage reaches stats through src.llm.usage_sink (installed in main()).
    extracted = await run_extract_stage(gene, snapshots, config, policy)

    sources = gate_sources(gene, extracted, config)
    merged, _merge_usage, merge_records = await run_merge_stage(gene, sources, config, policy)
    if merged is None:
        write_run_evidence(gene, {"from_cache": False, "outcome": "insufficient_evidence",
                                  "sources": snapshots, "llm": extracted.llm_records})
        return None

    merged = assemble(gene, merged, snapshots, extracted)
    enriched, enrich_snapshots = await run_enrich_stage(gene, merged, config, policy)
    run_level = await run_report_stage(
        gene, enriched, config, policy, snapshots["identity"]["data"] or {},
        context or RunContext())
    all_snapshots = {**snapshots, **enrich_snapshots, **run_level}
    llm_records = extracted.llm_records + merge_records

    live = (any(not s["cache_hit"] for s in snapshots.values())
            or any(not r["cache_hit"] for r in extracted.llm_records))
    if live:
        stats.genes_succeeded += 1
    else:
        stats.genes_remerged += 1

    write_run_evidence(gene, {
        "from_cache": False, "assembly_lookup_key": key,
        "sources": all_snapshots,
        "llm": [r["record"] for r in llm_records],
    })
    with open(ANNOTATIONS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(enriched) + "\n")

    if has_failure(enriched):
        log.warning("Gene %s: evidence has a failed source %s — not caching the "
                    "assembly, so the next run retries it", gene,
                    enriched.get("evidence_status"))
    else:
        deps = ([s["dependency"] for s in all_snapshots.values()]
                + [r["dependency"] for r in llm_records])
        assembly.write(policy, gene, key, enriched, deps,
                       assembly_fingerprints(gene), config)
    # After the assembly is final (and cached without it): report-only depth.
    await maybe_investigate(gene, enriched, config, policy, context,
                            snapshots["identity"]["data"])
    return enriched


ORCHESTRATOR_FETCHERS = {
    "pubmed": lambda gene, max_results, limit: _fetch_pubmed_depth(gene, max_results, limit),
    "extract": lambda gene, text, pmids, words: extract_from_text(gene, text, pmids,
                                                                  max_words=words),
    "chembl": lambda acc, pchembl, conf: fetch_direct_target_evidence(acc, pchembl, conf),
    "trials": lambda terms, cond, n: fetch_trials(terms, cond, n),
    "aliases": lambda gene: load_cached_gene_aliases(gene),
    "validated": lambda identity, axis: validated(identity, axis),
    "pubmed_text": lambda abstracts, words: pubmed_text(abstracts, words),
}


async def _fetch_pubmed_depth(gene: str, max_results: int, limit: int) -> dict:
    pmids = await search_pmids(gene, max_results, limit)
    return {"pmids": pmids, "abstracts": await fetch_abstracts(pmids)}


async def run_discovery(cfg: PipelineConfig) -> list[str]:
    """Discover candidates, write the gene list + pending inventory into the run
    directory, then announce it (the launcher reads the file on this line)."""
    channels = [c.strip() for c in cfg.discovery_channels.split(",") if c.strip()]
    found = await discover_targets_for_disease(
        cfg.disease_context, channels, cfg.discovery_limit_per_channel)
    genes = discovery.write_inventory(RUN_DIR, found)
    log.info(discovery.DISCOVERY_LINE.format(status="done", n=len(genes)))
    return genes


async def record_discovery_outcomes(
    genes: list[str], final_annotations: dict, errors: dict[str, str],
    cfg: PipelineConfig,
) -> None:
    """Give every discovered candidate exactly one terminal status."""
    policy = CachePolicy.from_config(cfg)
    unresolved = set()
    for gene in genes:
        if gene in final_annotations or gene in errors:
            continue
        try:
            ident = await snapshot_source("identity", gene, cfg, policy)
            if not (ident["data"] or {}).get("hgnc_symbol"):
                unresolved.add(gene)
        except Exception:  # noqa: BLE001 — classification only
            unresolved.add(gene)
    for gene in genes:
        status, reason = discovery.terminal_status(gene, final_annotations, errors, unresolved)
        discovery.append_status(RUN_DIR, gene, status, reason)
    discovery.consolidate(RUN_DIR)


async def maybe_investigate(
    gene: str, record: dict, cfg: PipelineConfig, policy: CachePolicy,
    context: RunContext | None, identity: dict | None = None,
) -> None:
    """Attach ``report_supplement`` when the adaptive loop is on. Writes no
    scored field (see src/orchestrator.py)."""
    if not cfg.enable_adaptive_loop:
        return
    context = context or RunContext()
    if context.budget is None:
        context.budget = RunBudget(cfg.adaptive_run_budget_calls)
    if identity is None:
        identity = (await snapshot_source("identity", gene, cfg, policy))["data"] or {}
    record["report_supplement"] = await investigate(
        gene, record, identity, cfg, policy, context.budget,
        make_action_runner(cfg, policy, ORCHESTRATOR_FETCHERS))


# Transient transport-level errors worth retrying. Logic/data errors
# (ValueError, KeyError, …) are intentionally excluded so they fail fast.
RETRYABLE_ERRORS = (
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.ReadTimeout,
    asyncio.TimeoutError,
)


async def run_gene_with_retry(
    gene: str, config: PipelineConfig, stats: RunStats,
    context: RunContext | None = None,
) -> dict | None:
    """Run all stages for a gene with retry on transient errors.

    Up to 3 attempts with exponential backoff (2s, 4s) on transport errors;
    non-retryable errors propagate immediately.
    """
    for attempt in range(1, 4):  # 3 attempts
        try:
            return await run_gene(gene, config, stats, context)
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
    # Every LLM call of the run — helper derivations, extraction, merge,
    # decisions, actions — reports its usage to stats at the call boundary.
    stats = RunStats()
    with usage_sink(stats.add_call):
        await _run(stats)


async def _run(stats: RunStats) -> None:
    (RUN_DIR / "raw").mkdir(parents=True, exist_ok=True)
    setup_logging(config.log_level, log_dir=RUN_DIR)
    # Point outputs/latest at this run so downstream tools (visualize_network.py,
    # etc.) can always find the most recent run's artifacts.
    _update_latest_pointer(RUN_DIR)
    log.info("Run output directory: %s", RUN_DIR)
    # Start each run with a fresh annotations log so re-runs don't accumulate.
    ANNOTATIONS_JSONL.unlink(missing_ok=True)

    # Flat files and the old raw/ layer predate the five-layer cache and are
    # never read; age-based pruning removes them once they expire.
    legacy = [p for p in Path(config.cache_dir).glob("*.json") if p.is_file()]
    if legacy:
        log.warning(
            "Found %d legacy flat cache file(s) in %s; they are ignored.",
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

    if config.enable_discovery:
        genes = await run_discovery(config)
        if not genes:
            log.warning("Discovery found no candidates for %r — nothing to annotate.",
                        config.disease_context)
            (RUN_DIR / "final_annotations.json").write_text("{}", encoding="utf-8")
            print(f"Discovery found no candidate targets for {config.disease_context!r}.")
            return
    else:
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

    stats.genes_total = len(genes)
    stats.alias_summary = alias_resolution_summary(genes)
    stats.extraction_model = config.extraction_model
    stats.merge_model = config.merge_model
    stats.prompt_version = EXTRACT_PROMPT_VERSION

    # Run-level snapshots (e.g. the cBioPortal panel) before per-gene work.
    context = await prepare_run_context(genes, config, CachePolicy.from_config(config))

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
                result = await run_gene_with_retry(gene, config, stats, context)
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
    if config.enable_discovery:
        errors = {g: str(r) for g, r in zip(genes, results) if isinstance(r, Exception)}
        await record_discovery_outcomes(genes, final_annotations, errors, config)

    # Write final merged JSON
    final_json_path = RUN_DIR / "final_annotations.json"
    with open(final_json_path, "w", encoding="utf-8") as f:
        json.dump(final_annotations, f, indent=2)
    log.info(
        "Wrote %d annotations → %s", len(final_annotations), final_json_path
    )

    # Run-level, report-only analyses (never feed the score).
    if context.panel and context.panel.get("data"):
        analysis = run_panel_analysis(context.panel["data"], sorted(final_annotations), config)
        atomic_write_json(RUN_DIR / "cbioportal_pairwise.json", analysis)
        log.info("Wrote cBioPortal pairwise analysis (%d pairs)", len(analysis["pairs"]))

    # Build network and prioritize
    G = build_target_network(final_annotations)
    save_network(G, str(RUN_DIR / "target_network.gpickle"))
    scores = scoring.score(G, config.disease_context)
    save_prioritized_tsv(scores, str(RUN_DIR / "prioritized_targets.tsv"))
    log.info("Scoring profile: %s", config.scoring_profile)
    compared = [p.strip() for p in config.compare_scoring_profiles.split(",") if p.strip()]
    if compared:
        # Paired comparison over the same records — no extra fetch or LLM cost.
        scoring.compare(G, compared, config.disease_context).to_csv(
            RUN_DIR / "profile_comparison.tsv", sep="\t", index=False)
    log.info("Top 5 targets: %s", [s["gene"] for s in scores[:5]])

    # Report-only claim inventory, after scoring: it reads the written records and
    # never changes them (src/claims.py).
    await report_claim_provenance(RUN_DIR, config)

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

    if config.enable_adaptive_loop and context.budget is not None:
        # Two different counters (src/orchestrator.py:RunBudget): decision steps
        # reserved, replays included, versus model calls actually billed.
        log.info("Adaptive loop: %d decision-step units reserved, %d left; "
                 "%d paid model calls (cache replays excluded)",
                 context.budget.reserved, context.budget.remaining,
                 context.budget.paid_model_calls)

    # Age-based eviction across every cache layer. Safe at any time: each run
    # directory already holds the evidence it consumed (raw/{gene}_raw.json).
    stats.cache_pruned = prune_cache(config)
    if stats.cache_pruned:
        log.info("Pruned %d expired cache files", stats.cache_pruned)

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

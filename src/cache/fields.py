"""Which cache layers each ``PipelineConfig`` field affects (plan Step 1b).

Every config field must be declared here — in one or more layers, or as having
no cache effect. ``tests/test_cache_fields.py`` fails when a field is missing,
which is what would have caught the historical gaps (``pubmed_include_gene_field``,
``fuzzy_threshold``, ``census_min_cells`` and ``max_tokens`` absent from every key).

The declarations are not just documentation: the key builders read them via
:func:`config_slice`, so declaring a field for a layer *is* putting it in that
layer's key.

Layers:
  source:<name>  the per-(source, gene) snapshot query key
  extract/merge  LLM request hashes (the rendered request already captures the
                 model/max_tokens, but the declaration keeps the audit complete)
  assembly       the deterministic per-gene assembly (reconciliation/enrich)
  scoring        post-hoc panel scoring only — deliberately in no per-gene key
  report         run-level, post-hoc report analysis only (e.g. cBioPortal
                 pairwise stats) — deliberately in no per-gene key
  derived        shapes a refs/ side cache whose *content* is fingerprinted into
                 a key (disease terms, gene aliases, census tissue, synonyms)
"""

from __future__ import annotations

import dataclasses
import re

PUBMED, UNIPROT, OPENTARGETS = "source:pubmed", "source:uniprot", "source:opentargets"
STRING, CELLXGENE = "source:string", "source:cellxgene"
CBIOPORTAL = "source:cbioportal"
DEPMAP, CHEMBL, TRIALS = "source:depmap", "source:chembl", "source:clinicaltrials"
SURFACE_HPA = "source:surface_hpa"
EXTRACT, MERGE, ASSEMBLY = "extract", "merge", "assembly"
SCORING, DERIVED, REPORT = "scoring", "derived", "report"

CONFIG_FIELD_LAYERS: dict[str, frozenset[str]] = {
    name: frozenset(layers) for name, layers in {
        "extraction_model": {EXTRACT},
        "merge_model": {MERGE},
        "max_tokens": {EXTRACT, MERGE},
        # Request-shaping for the 5.5 family (src/models.py): effort and the
        # thinking headroom enter the request hash when they change what is
        # sent; a fallback model changes who answered a refused request.
        "llm_effort": {EXTRACT, MERGE},
        "thinking_headroom_tokens": {EXTRACT, MERGE},
        "refusal_fallback_model": {EXTRACT, MERGE},
        "extraction_max_words": {EXTRACT},
        "confidence_threshold": {ASSEMBLY},
        "confidence_threshold_by_model": {ASSEMBLY},
        "pubmed_max_results": {PUBMED},
        "pubmed_extract_limit": {PUBMED},
        "pubmed_include_gene_field": {PUBMED},
        # Shapes the PubMed query (via the resolved terms), the extractor's system
        # prompt (captured by the request hash) and disease scoring.
        "disease_context": {PUBMED, EXTRACT, SCORING, TRIALS, DEPMAP},
        "disease_terms": {PUBMED, SCORING},
        "auto_disease_terms": {DERIVED},
        "disease_terms_cache_dir": {DERIVED},
        "disease_terms_max": {DERIVED},
        "disease_term_model": {DERIVED},
        "refresh_disease_terms": {DERIVED},
        "auto_gene_aliases": {DERIVED},
        "gene_aliases_cache_dir": {DERIVED},
        "gene_alias_max": {DERIVED},
        "refresh_gene_aliases": {DERIVED},
        "string_min_score": {STRING},
        "string_limit": {STRING},
        "gtex_vital_tpm_threshold": {ASSEMBLY},
        "gtex_tpm_threshold": {ASSEMBLY},
        "gtex_tier2_min_tissues": {ASSEMBLY},
        "gtex_tier1_penalty": {ASSEMBLY},
        "gtex_tier2_penalty": {ASSEMBLY},
        "enable_cellxgene": {CELLXGENE, ASSEMBLY},
        "census_version": {CELLXGENE},
        "census_tissue": {CELLXGENE},
        # Applied after the census query, so it re-filters a cached snapshot.
        "census_min_cells": {ASSEMBLY},
        "auto_census_tissue": {DERIVED},
        "refresh_census_tissue": {DERIVED},
        "census_tissue_model": {DERIVED},
        "census_tissue_cache_dir": {DERIVED},
        "census_tissue_max": {DERIVED},
        "weight_betweenness": {SCORING},
        "weight_degree": {SCORING},
        "weight_disease": {SCORING},
        "weight_druggability": {SCORING},
        "weight_cellxgene": {SCORING},
        "network_centrality_edge_types": {SCORING},
        "scoring_profile": {SCORING},
        "compare_scoring_profiles": {SCORING},
        "fuzzy_threshold": {ASSEMBLY},
        "synonym_candidates": {DERIVED},
        "synonym_model": {DERIVED},
        "auto_update_synonyms": {DERIVED},
        "enable_cbioportal": {CBIOPORTAL, ASSEMBLY},
        "cbioportal_study": {CBIOPORTAL},
        "cbioportal_molecular_profiles": {CBIOPORTAL},
        "cbioportal_min_profiled_samples": {REPORT},
        "cbioportal_fdr_threshold": {REPORT},
        "cbioportal_hypermutation_tmb": {REPORT},
        "enable_depmap": {DEPMAP, ASSEMBLY},
        "depmap_release": {DEPMAP},
        "depmap_dependency_threshold": {DEPMAP},
        "depmap_lineage_map": {DEPMAP},
        "enable_chembl": {CHEMBL, ASSEMBLY},
        "chembl_min_pchembl": {CHEMBL},
        "chembl_min_assay_confidence": {CHEMBL},
        "enable_clinical_trials": {TRIALS, ASSEMBLY},
        "clinical_trials_max_results": {TRIALS},
        # Gates the surface snapshots; hpa_release pins the HPA snapshot key.
        "enable_surface_evidence": {ASSEMBLY},
        "hpa_release": {SURFACE_HPA},
        # Gates the run-level claim-provenance artifact; the claim cache key is
        # built from the claims' own inputs (src/claims.py:ClaimInputs.key).
        "enable_claim_provenance": {REPORT},
        "enable_adaptive_loop": {REPORT},
        "adaptive_policy": {REPORT},
        "adaptive_judge_model": {REPORT},
        "adaptive_max_passes": {REPORT},
        "adaptive_call_timeout_s": {REPORT},
        "adaptive_call_retries": {REPORT},
        "adaptive_run_budget_calls": {REPORT},
        "adaptive_precheck_confidence": {REPORT},
    }.items()
}

# Fields that change no cached content: run control, logging, credentials,
# layout, and the cache's own switches.
NO_CACHE_EFFECT: frozenset[str] = frozenset({
    "gene_list", "semaphore_limit", "log_level", "ncbi_email", "ncbi_api_key",
    "census_cache_dir", "depmap_dir", "layout_seed", "layout_k", "run_dir", "enable_cache",
    "cache_dir", "prune_cache", "force_rerun", "force_remerge",
    "chat_model", "enable_discovery", "discovery_channels",
    "discovery_limit_per_channel", "force_refetch_sources", "cache_max_age_days", "refusal_max_attempts",
})


# ── what a run artifact may record (V2 Phase 3A security remediation) ─────────
#
# ``run_config.json`` used to dump every config field, credentials included.
# It now records an explicit allowlist: every field declared for a cache layer
# (the scientific settings) plus the run-control fields below. Every
# NO_CACHE_EFFECT field must be classified as recorded or credential
# (``tests/test_run_config_security.py``), so a new field cannot be recorded
# until someone decides which it is.

# Never written to a run artifact, never served or returned by a tool.
CREDENTIAL_FIELDS: frozenset[str] = frozenset({"ncbi_email", "ncbi_api_key"})

# Run-control fields recorded although they change no cached content.
RECORDED_RUN_FIELDS: frozenset[str] = frozenset({
    "gene_list", "semaphore_limit", "log_level", "census_cache_dir", "depmap_dir",
    "layout_seed", "layout_k", "run_dir", "enable_cache", "cache_dir", "prune_cache",
    "force_rerun", "force_remerge", "chat_model", "enable_discovery", "discovery_channels",
    "discovery_limit_per_channel", "force_refetch_sources", "cache_max_age_days",
    "refusal_max_attempts",
})

# A name that looks like a credential. Recorded fields may match it only if
# listed in REVIEWED_NON_SECRET_FIELDS (token *counts*, not tokens).
SECRET_NAME_RE = re.compile(r"key|secret|token|password|email|credential|auth", re.I)
REVIEWED_NON_SECRET_FIELDS: frozenset[str] = frozenset({"max_tokens", "thinking_headroom_tokens"})


def recorded_config_fields() -> frozenset[str]:
    """Config fields a run artifact may record: the allowlist."""
    return frozenset(CONFIG_FIELD_LAYERS) | RECORDED_RUN_FIELDS


def recordable_config(values: dict) -> dict:
    """The allowlisted subset of a config dict, for ``run_config.json``."""
    allowed = recorded_config_fields()
    return {k: v for k, v in values.items() if k in allowed}


def is_credential_name(name: str) -> bool:
    """A credential field, or a name that looks like one and is not reviewed."""
    return name in CREDENTIAL_FIELDS or (
        bool(SECRET_NAME_RE.search(name)) and name not in REVIEWED_NON_SECRET_FIELDS)


def strip_credentials(values: dict) -> tuple[dict, list[str]]:
    """``values`` without credential-like names, and the names removed.

    For historical ``run_config.json`` files and for serving them: unlike
    :func:`recordable_config` it keeps fields that no longer exist in
    ``PipelineConfig``, so an old run's recorded settings survive."""
    removed = sorted(k for k in values if is_credential_name(k))
    return {k: v for k, v in values.items() if k not in removed}, removed


def fields_for(layer: str) -> tuple[str, ...]:
    """Config fields declared for ``layer``, in sorted order (stable keys)."""
    return tuple(sorted(f for f, ls in CONFIG_FIELD_LAYERS.items() if layer in ls))


def config_slice(config, layer: str) -> dict:
    """``{field: value}`` for every field declared for ``layer``; sets are sorted
    so the slice hashes stably."""
    out = {}
    for name in fields_for(layer):
        value = getattr(config, name)
        out[name] = sorted(value) if isinstance(value, (set, frozenset)) else value
    return out


def undeclared_fields(config_cls) -> set[str]:
    """Config fields declared nowhere — must be empty (enforced by a test)."""
    names = {f.name for f in dataclasses.fields(config_cls)}
    return names - set(CONFIG_FIELD_LAYERS) - NO_CACHE_EFFECT

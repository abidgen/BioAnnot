"""Centralized pipeline configuration.

A single dataclass that reads every environment variable used across the
pipeline, so configuration lives in one place rather than being scattered
through os.getenv() calls in each module. Import the shared ``config`` instance:

    from src.config import config

Each field reads its environment variable through ``default_factory``, so
``PipelineConfig()`` re-reads the current environment on every instantiation
(rather than freezing values at class-definition time). Scoring weights are
validated to sum to 1.0 on construction.
"""

from dataclasses import dataclass, field
import datetime
import os



def parse_model_floats(text: str) -> dict[str, float]:
    """``"model-a=0.4, model-b=0.5"`` → ``{"model-a": 0.4, "model-b": 0.5}``."""
    out: dict[str, float] = {}
    for item in filter(None, (p.strip() for p in text.split(","))):
        model, sep, value = item.partition("=")
        if not sep or not model.strip():
            raise ValueError(f"Expected model=value, got {item!r}")
        out[model.strip()] = float(value)
    return out


@dataclass
class PipelineConfig:
    # Models
    extraction_model: str = field(
        default_factory=lambda: os.getenv("EXTRACTION_MODEL", "claude-opus-4-8"))
    merge_model: str = field(
        default_factory=lambda: os.getenv("MERGE_MODEL", "claude-sonnet-4-6"))
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS", "4096")))
    # Word budget the extractor truncates concatenated source text to before the
    # LLM call. ~5000 words ≈ 20 abstracts, matching pubmed_extract_limit so the
    # full relevance-ranked slice is actually seen rather than cut off.
    extraction_max_words: int = field(
        default_factory=lambda: int(os.getenv("EXTRACTION_MAX_WORDS", "5000")))

    # Pipeline
    # Path to the newline-delimited gene symbol list. Overridable so a caller can
    # hand a run its own immutable input file (the web UI writes one per run into
    # the run directory) instead of everyone sharing inputs/target_genes.txt.
    gene_list: str = field(
        default_factory=lambda: os.getenv("GENE_LIST", "inputs/target_genes.txt"))
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.65")))
    # Per-model overrides of confidence_threshold, keyed by the model that
    # *served* the extraction (a refusal fallback can differ from
    # extraction_model). Models rate their own confidence on different scales:
    # on 2026-12-06 Sonnet 5.5 rated the same UniProt/OpenTargets text 0.40–0.60
    # where Sonnet 4.6 gave 0.62–0.88, so one cutoff silently dropped every
    # structured source. Env form: "claude-sonnet-5-5=0.45,claude-opus-5-5=0.5".
    confidence_threshold_by_model: dict = field(
        default_factory=lambda: parse_model_floats(
            os.getenv("CONFIDENCE_THRESHOLD_BY_MODEL", "")))
    # Candidate pool depth for the ESearch query (retmax). Fetched relevance-first,
    # then sliced to pubmed_extract_limit — a pool deeper than the limit buffers
    # against validate_pmids() drops so the top relevant hits survive.
    pubmed_max_results: int = field(
        default_factory=lambda: int(os.getenv("PUBMED_MAX_RESULTS", "50")))
    # How many validated, relevance-ranked PMIDs actually reach the extractor.
    # Sized to extraction_max_words (~5000 words ≈ 20 abstracts) so the full slice
    # is seen; a deeper set past this would be cut off by truncation.
    pubmed_extract_limit: int = field(
        default_factory=lambda: int(os.getenv("PUBMED_EXTRACT_LIMIT", "20")))
    semaphore_limit: int = field(
        default_factory=lambda: int(os.getenv("SEMAPHORE_LIMIT", "3")))
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Disease context
    disease_context: str = field(
        default_factory=lambda: os.getenv("DISEASE_CONTEXT", "cancer"))
    disease_terms: set = field(default_factory=lambda: set(
        os.getenv("DISEASE_TERMS",
        "cancer,tumor,carcinoma,sarcoma,lymphoma,leukemia,"
        "melanoma,adenocarcinoma,glioma,myeloma,blastoma,"
        "tumour,neoplasm,malignancy").split(",")
    ))
    # Auto-derived disease terms. When enabled (and DISEASE_TERMS is not set
    # manually), the pipeline expands DISEASE_CONTEXT into a synonym set once at
    # startup — MeSH entry terms + an LLM pass — and caches it under
    # disease_terms_cache_dir, so a single DISEASE_CONTEXT label replaces the
    # manual DISEASE_TERMS list. See src/disease_terms.py.
    auto_disease_terms: bool = field(
        default_factory=lambda: os.getenv("AUTO_DISEASE_TERMS", "true").lower() == "true")
    disease_terms_cache_dir: str = field(
        default_factory=lambda: os.getenv("DISEASE_TERMS_CACHE_DIR", "refs/disease_terms/"))
    # Cap on the number of LLM-suggested synonyms folded into scoring_terms.
    disease_terms_max: int = field(
        default_factory=lambda: int(os.getenv("DISEASE_TERMS_MAX", "12")))
    disease_term_model: str = field(
        default_factory=lambda: os.getenv("DISEASE_TERM_MODEL", "claude-sonnet-4-6"))
    # Force regeneration of the disease-terms cache even if a file already exists.
    refresh_disease_terms: bool = field(
        default_factory=lambda: os.getenv("REFRESH_DISEASE_TERMS", "false").lower() == "true")

    # Auto-derived gene aliases. The PubMed query anchors on the gene symbol in
    # [tiab], which alone misses the literature that only uses a protein/common
    # name (CD276 → "B7-H3", B4GALNT1 → "GD2 synthase"). When enabled, each gene's
    # aliases are derived once at startup — NCBI Gene esummary + an LLM pass — and
    # cached under gene_aliases_cache_dir. See src/gene_aliases.py.
    auto_gene_aliases: bool = field(
        default_factory=lambda: os.getenv("AUTO_GENE_ALIASES", "true").lower() == "true")
    gene_aliases_cache_dir: str = field(
        default_factory=lambda: os.getenv("GENE_ALIASES_CACHE_DIR", "refs/gene_aliases/"))
    # Cap on aliases folded into the PubMed OR-clause (keeps the query bounded).
    gene_alias_max: int = field(
        default_factory=lambda: int(os.getenv("GENE_ALIAS_MAX", "8")))
    # Force regeneration of the gene-alias cache even if a file already exists.
    refresh_gene_aliases: bool = field(
        default_factory=lambda: os.getenv("REFRESH_GENE_ALIASES", "false").lower() == "true")
    # Union PubMed's [gene] field into the gene clause alongside the [tiab] anchor.
    # Off by default: [gene] was only ever there to compensate for missing aliases,
    # and now that they are derived properly it contributes almost no new on-target
    # hits (measured, neuroblastoma context: CD276 +1, B4GALNT1 +0, GPC2 +4) while
    # re-admitting papers that merely index the gene without discussing it — the
    # GPC2 top-20 goes from one off-target paper at rank 1 to zero when it is off.
    # Set PUBMED_INCLUDE_GENE_FIELD=true to restore the wider, noisier behavior.
    pubmed_include_gene_field: bool = field(
        default_factory=lambda: os.getenv(
            "PUBMED_INCLUDE_GENE_FIELD", "false").lower() == "true")

    # NCBI
    ncbi_email: str = field(
        default_factory=lambda: os.getenv("NCBI_EMAIL", ""))
    ncbi_api_key: str = field(
        default_factory=lambda: os.getenv("NCBI_API_KEY", ""))

    # STRING
    string_min_score: int = field(
        default_factory=lambda: int(os.getenv("STRING_MIN_SCORE", "700")))
    string_limit: int = field(
        default_factory=lambda: int(os.getenv("STRING_LIMIT", "50")))

    # GTEx (two-tier normal-tissue safety filter)
    # Tier 1 (vital organs): any single organ above this TPM → hard flag.
    gtex_vital_tpm_threshold: float = field(
        default_factory=lambda: float(os.getenv("GTEX_VITAL_TPM_THRESHOLD", "5.0")))
    # Tier 2 (secondary sensitive tissues): ≥ gtex_tier2_min_tissues above this TPM → soft flag.
    gtex_tpm_threshold: float = field(
        default_factory=lambda: float(os.getenv("GTEX_TPM_THRESHOLD", "10.0")))
    gtex_tier2_min_tissues: int = field(
        default_factory=lambda: int(os.getenv("GTEX_TIER2_MIN_TISSUES", "2")))
    # Composite-score multipliers for a flagged target (tier 1 takes precedence).
    gtex_tier1_penalty: float = field(
        default_factory=lambda: float(os.getenv("GTEX_TIER1_PENALTY", "0.60")))
    gtex_tier2_penalty: float = field(
        default_factory=lambda: float(os.getenv("GTEX_TIER2_PENALTY", "0.80")))

    # CellxGene
    enable_cellxgene: bool = field(
        default_factory=lambda: os.getenv("ENABLE_CELLXGENE", "true").lower() == "true")
    census_version: str = field(
        default_factory=lambda: os.getenv("CENSUS_VERSION", "2024-07-01"))
    census_min_cells: int = field(
        default_factory=lambda: int(os.getenv("CENSUS_MIN_CELLS", "50")))
    census_cache_dir: str = field(
        default_factory=lambda: os.getenv("CENSUS_CACHE_DIR", "refs/census_cache/"))
    # Auto-derived Census tissue set. When enabled (and CENSUS_TISSUE is not set
    # manually), the pipeline picks the most relevant `tissue_general` terms for
    # DISEASE_CONTEXT once at startup — the live Census vocabulary constrains a
    # ranked LLM choice — and caches them under census_tissue_cache_dir. Many
    # diseases span >1 tissue (neuroblastoma: adrenal gland + central nervous
    # system), so this is a ranked list; the fetcher queries `tissue_general in
    # [...]`. The resolved set is written back onto census_tissue (comma-joined) so
    # the final cache key tracks it. See src/census_tissue.py.
    # NOTE: census_tissue holds a comma-separated string (one or more tissues).
    census_tissue: str = field(
        default_factory=lambda: os.getenv("CENSUS_TISSUE", "lung"))
    auto_census_tissue: bool = field(
        default_factory=lambda: os.getenv("AUTO_CENSUS_TISSUE", "true").lower() == "true")
    refresh_census_tissue: bool = field(
        default_factory=lambda: os.getenv("REFRESH_CENSUS_TISSUE", "false").lower() == "true")
    census_tissue_model: str = field(
        default_factory=lambda: os.getenv("CENSUS_TISSUE_MODEL", "claude-sonnet-4-6"))
    census_tissue_cache_dir: str = field(
        default_factory=lambda: os.getenv("CENSUS_TISSUE_CACHE_DIR", "refs/census_tissue/"))
    # Cap on the number of tissues in the auto-derived ranked set.
    census_tissue_max: int = field(
        default_factory=lambda: int(os.getenv("CENSUS_TISSUE_MAX", "3")))

    # Scoring weights (must sum to 1.0)
    weight_betweenness: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_BETWEENNESS", "0.25")))
    weight_degree: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_DEGREE", "0.15")))
    weight_disease: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_DISEASE", "0.35")))
    weight_druggability: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_DRUGGABILITY", "0.10")))
    weight_cellxgene: float = field(
        default_factory=lambda: float(os.getenv("WEIGHT_CELLXGENE", "0.15")))

    # Scoring profile (src/scoring.py). baseline_v1 is the frozen formula;
    # experimental_v2 must be chosen explicitly. A comma list in
    # COMPARE_SCORING_PROFILES writes a side-by-side profile_comparison.tsv.
    scoring_profile: str = field(
        default_factory=lambda: os.getenv("SCORING_PROFILE", "baseline_v1"))
    compare_scoring_profiles: str = field(
        default_factory=lambda: os.getenv("COMPARE_SCORING_PROFILES", ""))

    # Edge types centrality is computed over (plan Step 4a). New edge types are
    # excluded unless listed here, so adding one never silently moves scores.
    network_centrality_edge_types: str = field(
        default_factory=lambda: os.getenv(
            "NETWORK_CENTRALITY_EDGE_TYPES",
            "pathway_comembership,go_bp_comembership,direct_interaction,"
            "string_interaction"))

    # Fuzzy matching
    fuzzy_threshold: int = field(
        default_factory=lambda: int(os.getenv("FUZZY_THRESHOLD", "85")))
    synonym_candidates: int = field(
        default_factory=lambda: int(os.getenv("SYNONYM_CANDIDATES", "10")))
    synonym_model: str = field(
        default_factory=lambda: os.getenv("SYNONYM_MODEL", "claude-sonnet-4-6"))
    auto_update_synonyms: bool = field(
        default_factory=lambda: os.getenv("AUTO_UPDATE_SYNONYMS", "false").lower() == "true")

    # Layout
    layout_seed: int = field(
        default_factory=lambda: int(os.getenv("LAYOUT_SEED", "42")))
    layout_k: float = field(
        default_factory=lambda: float(os.getenv("LAYOUT_K", "2.5")))

    # Per-run output directory. Every run writes its artifacts (raw extractions,
    # annotations.jsonl, final_annotations.json, target_network.gpickle,
    # prioritized_targets.tsv, pipeline.log, batch_id.txt) into a timestamped
    # subdirectory so runs never overwrite each other. Set RUN_DIR to pin a run to
    # a specific directory (e.g. to resume/append to an existing one). The resume
    # cache is deliberately NOT under here — it lives at cache_dir and is shared
    # across runs so caching survives from one run to the next.
    run_dir: str = field(
        default_factory=lambda: os.getenv(
            "RUN_DIR",
            os.path.join(
                "outputs", "runs",
                datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            ),
        )
    )

    # On-disk resume cache (skip a gene's stages if a prior run cached it)
    enable_cache: bool = field(
        default_factory=lambda:
        os.getenv("ENABLE_CACHE", "true").lower() == "true"
    )
    cache_dir: str = field(
        default_factory=lambda: os.getenv("CACHE_DIR", "outputs/cache/")
    )
    # Prune stale cache files (keys no longer matching the current config) after a
    # successful run. Independent of enable_cache so pruning can be turned off
    # without disabling the cache itself.
    prune_cache: bool = field(
        default_factory=lambda:
        os.getenv("PRUNE_CACHE", "true").lower() == "true"
    )
    # Force a fresh run: bypass BOTH cache layers (raw + final) and recompute the
    # whole chain, rewriting both caches.
    force_rerun: bool = field(
        default_factory=lambda:
        os.getenv("FORCE_RERUN", "false").lower() == "true"
    )
    # Force a re-merge: bypass the final cache only, replay merge + enrich from the
    # raw extraction cache, and rewrite the final cache. Skips fetch + extract (no
    # fetch/extract API calls); the merge model still runs for multi-source genes,
    # so this is free only for single-source genes and otherwise costs merge tokens
    # — far cheaper than a full rerun. Ignored when force_rerun is set (that
    # bypasses everything).
    force_remerge: bool = field(
        default_factory=lambda:
        os.getenv("FORCE_REMERGE", "false").lower() == "true"
    )

    # cBioPortal (plan Step 2) — report-only; off until a user opts in. One
    # explicit study per run; no cross-study selection or aggregation in v1.
    enable_cbioportal: bool = field(
        default_factory=lambda: os.getenv("ENABLE_CBIOPORTAL", "false").lower() == "true")
    cbioportal_study: str = field(
        default_factory=lambda: os.getenv("CBIOPORTAL_STUDY", ""))
    cbioportal_molecular_profiles: str = field(
        default_factory=lambda: os.getenv(
            "CBIOPORTAL_MOLECULAR_PROFILES", "MUTATION_EXTENDED,COPY_NUMBER_ALTERATION"))
    # Minimum jointly profiled samples for a gene pair to enter the FDR family.
    cbioportal_min_profiled_samples: int = field(
        default_factory=lambda: int(os.getenv("CBIOPORTAL_MIN_PROFILED_SAMPLES", "20")))
    cbioportal_fdr_threshold: float = field(
        default_factory=lambda: float(os.getenv("CBIOPORTAL_FDR_THRESHOLD", "0.10")))
    # > 0 adds a labeled sensitivity analysis excluding samples above this TMB
    # (mutations/Mb). 0 = off. Never applied to the primary analysis.
    cbioportal_hypermutation_tmb: float = field(
        default_factory=lambda: float(os.getenv("CBIOPORTAL_HYPERMUTATION_TMB", "0")))

    # DepMap (plan Step 3a) — report-only; off by default (large first download).
    enable_depmap: bool = field(
        default_factory=lambda: os.getenv("ENABLE_DEPMAP", "false").lower() == "true")
    depmap_release: str = field(
        default_factory=lambda: os.getenv("DEPMAP_RELEASE", "DepMap Public 24Q4"))
    depmap_dir: str = field(
        default_factory=lambda: os.getenv("DEPMAP_DIR", "refs/depmap/"))
    # Chronos gene effect below this = "dependent" (the one definition used).
    depmap_dependency_threshold: float = field(
        default_factory=lambda: float(os.getenv("DEPMAP_DEPENDENCY_THRESHOLD", "-0.5")))
    # Explicit disease → DepMap lineage labels (matched against OncotreeLineage
    # or OncotreePrimaryDisease); never inferred. "disease=Label|Label; ..."
    depmap_lineage_map: str = field(
        default_factory=lambda: os.getenv(
            "DEPMAP_LINEAGE_MAP",
            "neuroblastoma=Neuroblastoma;rhabdomyosarcoma=Embryonal Rhabdomyosarcoma"
            "|Alveolar Rhabdomyosarcoma|Rhabdomyosarcoma"))

    # ChEMBL (plan Step 3b) — report-only; off by default.
    enable_chembl: bool = field(
        default_factory=lambda: os.getenv("ENABLE_CHEMBL", "false").lower() == "true")
    chembl_min_pchembl: float = field(
        default_factory=lambda: float(os.getenv("CHEMBL_MIN_PCHEMBL", "6.0")))
    # 9 = direct single-protein assignment only; 8 also admits homology-assigned
    # records, which are labeled as such.
    chembl_min_assay_confidence: int = field(
        default_factory=lambda: int(os.getenv("CHEMBL_MIN_ASSAY_CONFIDENCE", "9")))

    # ClinicalTrials.gov (plan Step 3c) — report-only; off by default.
    enable_clinical_trials: bool = field(
        default_factory=lambda: os.getenv("ENABLE_CLINICAL_TRIALS", "false").lower() == "true")
    clinical_trials_max_results: int = field(
        default_factory=lambda: int(os.getenv("CLINICAL_TRIALS_MAX_RESULTS", "20")))

    # Surface evidence (V2 Phase 2) — UniProt topology, HPA, CSPA; report-only,
    # deterministic (no LLM); off by default.
    enable_surface_evidence: bool = field(
        default_factory=lambda: os.getenv("ENABLE_SURFACE_EVIDENCE", "false").lower() == "true")
    # HPA release the per-gene XML must report; a different served release fails.
    hpa_release: str = field(default_factory=lambda: os.getenv("HPA_RELEASE", "26"))

    # Claim provenance (V2 Phase 4A) — deterministic, report-only claim inventory
    # written to <run>/claim_provenance.json; never touches a record. Off by default.
    enable_claim_provenance: bool = field(
        default_factory=lambda: os.getenv("ENABLE_CLAIM_PROVENANCE", "false").lower() == "true")

    # Bounded orchestration over report-only depth (plan Step 5). Off by default;
    # never changes any scored field.
    enable_adaptive_loop: bool = field(
        default_factory=lambda: os.getenv("ENABLE_ADAPTIVE_LOOP", "false").lower() == "true")
    # "llm" (decision model) or "rules" (deterministic baseline policy).
    adaptive_policy: str = field(
        default_factory=lambda: os.getenv("ADAPTIVE_POLICY", "llm"))
    adaptive_judge_model: str = field(
        default_factory=lambda: os.getenv("ADAPTIVE_JUDGE_MODEL", "claude-sonnet-4-6"))
    adaptive_max_passes: int = field(
        default_factory=lambda: int(os.getenv("ADAPTIVE_MAX_PASSES", "2")))
    adaptive_call_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("ADAPTIVE_CALL_TIMEOUT_S", "60")))
    adaptive_call_retries: int = field(
        default_factory=lambda: int(os.getenv("ADAPTIVE_CALL_RETRIES", "1")))
    # Decision calls across the whole run (reserved at dispatch incl. retries).
    adaptive_run_budget_calls: int = field(
        default_factory=lambda: int(os.getenv("ADAPTIVE_RUN_BUDGET_CALLS", "50")))
    # Skip the decision call when confidence ≥ this and ≥ 2 sources merged.
    adaptive_precheck_confidence: float = field(
        default_factory=lambda: float(os.getenv("ADAPTIVE_PRECHECK_CONFIDENCE", "0.85")))

    # Autonomous target discovery (plan Step 8). When on, the gene list comes
    # from OpenTargets for DISEASE_CONTEXT instead of GENE_LIST. Off by default.
    enable_discovery: bool = field(
        default_factory=lambda: os.getenv("ENABLE_DISCOVERY", "false").lower() == "true")
    # Evidence datatype channels, each ranked on its own score, then unioned.
    discovery_channels: str = field(
        default_factory=lambda: os.getenv(
            "DISCOVERY_CHANNELS",
            "genetic_association,somatic_mutation,rna_expression,animal_model"))
    discovery_limit_per_channel: int = field(
        default_factory=lambda: int(os.getenv("DISCOVERY_LIMIT_PER_CHANNEL", "10")))

    # Conversational CLI (agent_cli.py, plan Step 7). Held on the tested model
    # until the 5.5-family move (plan Step 0c) is evaluated.
    chat_model: str = field(
        default_factory=lambda: os.getenv("CHAT_MODEL", "claude-sonnet-4-6"))

    # Force a re-fetch of the per-source snapshots only (PubMed, UniProt,
    # OpenTargets, STRING, CellxGene). Extraction / merge / assembly are reused
    # when the re-fetched content hash is unchanged. See src/cache/.
    force_refetch_sources: bool = field(
        default_factory=lambda:
        os.getenv("FORCE_REFETCH_SOURCES", "false").lower() == "true"
    )
    # Age-based eviction for the shared cache (every layer, by stored_at). Each
    # run directory keeps the evidence it consumed, so eviction never loses a
    # past run's reproducibility.
    cache_max_age_days: int = field(
        default_factory=lambda: int(os.getenv("CACHE_MAX_AGE_DAYS", "90"))
    )
    # Total LLM attempts for one exact request before a refusal stops being
    # retried and is surfaced for human review (src/cache/attempts.py).
    refusal_max_attempts: int = field(
        default_factory=lambda: int(os.getenv("REFUSAL_MAX_ATTEMPTS", "2"))
    )
    # Plan Step 0c (5.5-family models). Effort for extraction/merge calls
    # (output_config.effort): "" sends none (the model's default). Sent only to
    # models that accept the level (src/models.py).
    llm_effort: str = field(
        default_factory=lambda: os.getenv("LLM_EFFORT", "").strip().lower())
    # Added to max_tokens for models that think by default (5.5 family), so
    # thinking tokens can't truncate the structured record. 0 on Sonnet 4.6.
    thinking_headroom_tokens: int = field(
        default_factory=lambda: int(os.getenv("THINKING_HEADROOM_TOKENS", "8000")))
    # When a call is declined (stop_reason "refusal"), resend it once to this
    # model and record which model answered. "" = no fallback. The 5.5 family's
    # server-side fallback does not retry "bio" declines — the category a
    # biomedical pipeline is likely to hit — so this is client-side.
    refusal_fallback_model: str = field(
        default_factory=lambda: os.getenv("REFUSAL_FALLBACK_MODEL", "").strip())

    def confidence_threshold_for(self, model: str | None) -> float:
        """The confidence gate for an extraction served by ``model``."""
        return self.confidence_threshold_by_model.get(model or "", self.confidence_threshold)

    def __post_init__(self):
        for model, value in self.confidence_threshold_by_model.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Confidence threshold for {model} must be in [0, 1], "
                                 f"got {value}")
        total = (self.weight_betweenness + self.weight_degree +
                 self.weight_disease + self.weight_druggability +
                 self.weight_cellxgene)
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.3f}")


config = PipelineConfig()

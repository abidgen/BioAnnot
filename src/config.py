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

    def __post_init__(self):
        total = (self.weight_betweenness + self.weight_degree +
                 self.weight_disease + self.weight_druggability +
                 self.weight_cellxgene)
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.3f}")


config = PipelineConfig()

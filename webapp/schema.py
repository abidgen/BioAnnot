"""Form metadata for every PipelineConfig field.

``src/config.py`` knows each setting's env var, type, and default, but not how to
present it to someone who has never opened a terminal — a label, a one-line
explanation, which widget to use, and what a sane range is. That lives here.

The form is generated from this list, so a field without an entry simply would
not appear. ``tests/test_webapp.py`` asserts the names here match
``dataclasses.fields(PipelineConfig)`` exactly, which turns "someone added a
config field and forgot the UI" from a silent omission into a failing test.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

from src.cache.fields import CREDENTIAL_FIELDS
from src.config import PipelineConfig

# Model IDs offered in the model pickers. Rendered as a <datalist> rather than a
# closed <select> so a newer model can be typed in without a code change.
#
# No model is reproducible run-to-run any more: src/llm.py sends no
# temperature (current models reject it), so reproducibility comes from the
# resume cache, not decoding. claude-sonnet-4-6 stays first as the tested
# default; the 5.5 family is offered but not yet validated for this pipeline.
MODEL_SUGGESTIONS = (
    "claude-sonnet-4-6",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
    "claude-opus-4-6",
    "claude-haiku-4-5",
)

# Fields the app owns and the user must not edit: the launcher assigns a fresh
# run directory per run and writes that run's own gene file. Shown read-only so
# the form still accounts for every config field.
APP_MANAGED = frozenset({"run_dir", "gene_list"})

# Group render order. "Run" comes first and open; everything else is collapsed.
GROUP_ORDER = (
    "Run",
    "Models",
    "Pipeline",
    "Disease context",
    "Gene aliases",
    "NCBI",
    "STRING",
    "GTEx safety",
    "CellxGene",
    "Extra data sources",
    "Target discovery",
    "Adaptive investigation",
    "Scoring weights",
    "Pathway matching",
    "Layout",
    "Cache",
    "Managed by the app",
)


@dataclass(frozen=True)
class FormField:
    """How one PipelineConfig field is presented in the browser."""

    name: str          # PipelineConfig field name
    env: str           # environment variable the pipeline reads
    group: str
    label: str
    widget: str        # text | number | checkbox | textarea | select
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    app_managed: bool = False
    # Manual overrides whose meaning is "blank = derive it automatically". Their
    # PipelineConfig default is a fallback value the pipeline only uses when
    # auto-derivation is off, so showing it pre-filled would tell the user that
    # auto-derivation has been overridden when it hasn't.
    blank_when_unset: bool = False


def _f(name, env, group, label, widget, help="", **kw) -> FormField:
    return FormField(
        name=name, env=env, group=group, label=label, widget=widget, help=help,
        app_managed=name in APP_MANAGED, **kw
    )


FIELDS: tuple[FormField, ...] = (
    # ---- Run (the two things every run needs) ----------------------------
    _f("disease_context", "DISEASE_CONTEXT", "Run", "Disease context", "text",
       "The disease this run is about, e.g. neuroblastoma or rhabdomyosarcoma. "
       "Drives the PubMed query, the extraction prompt, scoring, and the tissue "
       "picked for single-cell expression. Changing it makes the run cold.",
       suggestions=("neuroblastoma", "rhabdomyosarcoma", "cancer")),

    # ---- Models ----------------------------------------------------------
    _f("extraction_model", "EXTRACTION_MODEL", "Models", "Extraction model", "text",
       "Reads abstracts and database records and pulls out structured annotations. "
       "The bulk of the cost. Output varies a little between cold runs on any "
       "model; cached results are reused, so warm reruns are stable.",
       suggestions=MODEL_SUGGESTIONS),
    _f("merge_model", "MERGE_MODEL", "Models", "Merge model", "text",
       "Reconciles the per-source annotations for a gene into one record. Cheaper "
       "than extraction — only runs for genes with more than one source.",
       suggestions=MODEL_SUGGESTIONS),
    _f("chat_model", "CHAT_MODEL", "Models", "Assistant model", "text",
       "Model behind the command-line assistant (agent_cli.py). Not used by runs.",
       suggestions=MODEL_SUGGESTIONS),
    _f("max_tokens", "MAX_TOKENS", "Models", "Max response tokens", "number",
       "Ceiling on each model reply. Raise only if annotations look truncated.",
       minimum=256, maximum=32768, step=256),
    _f("extraction_max_words", "EXTRACTION_MAX_WORDS", "Models",
       "Extraction input budget (words)", "number",
       "Source text is truncated to this before the model sees it. ~5000 words is "
       "about 20 abstracts — keep it in step with the PubMed extract limit.",
       minimum=500, maximum=50000, step=500),

    # ---- Pipeline --------------------------------------------------------
    _f("confidence_threshold", "CONFIDENCE_THRESHOLD", "Pipeline",
       "Confidence threshold", "number",
       "Extractions scoring below this are dropped before the merge. A gene with "
       "no surviving source is skipped entirely.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("pubmed_max_results", "PUBMED_MAX_RESULTS", "Pipeline",
       "PubMed candidate pool", "number",
       "How many relevance-ranked hits to pull per gene before validating IDs. "
       "Deeper than the extract limit on purpose, so dropped IDs don't cost you "
       "the best papers.",
       minimum=1, maximum=500, step=10),
    _f("pubmed_extract_limit", "PUBMED_EXTRACT_LIMIT", "Pipeline",
       "Abstracts sent to the model", "number",
       "The best N validated abstracts actually handed to the extractor.",
       minimum=1, maximum=200, step=5),
    _f("semaphore_limit", "SEMAPHORE_LIMIT", "Pipeline", "Genes in parallel", "number",
       "How many genes are processed at once. Raise for speed, lower if you hit "
       "API rate limits (429s).",
       minimum=1, maximum=20, step=1),
    _f("log_level", "LOG_LEVEL", "Pipeline", "Log detail", "select",
       "DEBUG is very verbose; INFO is the normal setting.",
       choices=("DEBUG", "INFO", "WARNING", "ERROR")),

    # ---- Disease context -------------------------------------------------
    _f("auto_disease_terms", "AUTO_DISEASE_TERMS", "Disease context",
       "Derive search terms automatically", "checkbox",
       "Expands the disease name into a synonym set (MeSH plus one model call) and "
       "caches it. Turn off to use the manual term list below."),
    _f("disease_terms", "DISEASE_TERMS", "Disease context",
       "Manual search terms", "textarea",
       "Comma-separated. Leave blank to use the auto-derived set — anything here "
       "overrides it completely.",
       blank_when_unset=True),
    _f("disease_terms_max", "DISEASE_TERMS_MAX", "Disease context",
       "Max derived synonyms", "number",
       "Cap on auto-derived synonyms folded into scoring.",
       minimum=1, maximum=50, step=1),
    _f("disease_term_model", "DISEASE_TERM_MODEL", "Disease context",
       "Term-expansion model", "text",
       "One cheap call per new disease context; the result is cached.",
       suggestions=MODEL_SUGGESTIONS),
    _f("refresh_disease_terms", "REFRESH_DISEASE_TERMS", "Disease context",
       "Rebuild term cache", "checkbox",
       "Regenerate the cached synonym set even if one already exists."),
    _f("disease_terms_cache_dir", "DISEASE_TERMS_CACHE_DIR", "Disease context",
       "Term cache directory", "text",
       "Where derived disease terms are stored between runs."),

    # ---- Gene aliases ----------------------------------------------------
    _f("auto_gene_aliases", "AUTO_GENE_ALIASES", "Gene aliases",
       "Derive gene aliases automatically", "checkbox",
       "Finds each gene's other names so the PubMed search catches papers that only "
       "use the protein name (CD276 → B7-H3). Strongly recommended."),
    _f("gene_alias_max", "GENE_ALIAS_MAX", "Gene aliases", "Max aliases per gene", "number",
       "Cap on aliases folded into the PubMed query, to keep it bounded.",
       minimum=0, maximum=30, step=1),
    _f("refresh_gene_aliases", "REFRESH_GENE_ALIASES", "Gene aliases",
       "Rebuild alias cache", "checkbox",
       "Regenerate cached aliases even if they already exist."),
    _f("pubmed_include_gene_field", "PUBMED_INCLUDE_GENE_FIELD", "Gene aliases",
       "Also search PubMed's gene field", "checkbox",
       "Wider but noisier: re-admits papers that merely index the gene without "
       "discussing it. Off by default."),
    _f("gene_aliases_cache_dir", "GENE_ALIASES_CACHE_DIR", "Gene aliases",
       "Alias cache directory", "text",
       "Where derived gene aliases are stored between runs."),

    # ---- NCBI ------------------------------------------------------------
    _f("ncbi_email", "NCBI_EMAIL", "NCBI", "Contact email", "text",
       "Required by NCBI's usage policy for automated PubMed queries. Leave blank to use "
       "the value in .env, which is never shown here or recorded in a run."),
    _f("ncbi_api_key", "NCBI_API_KEY", "NCBI", "API key (optional)", "text",
       "Raises the PubMed rate limit from 3 to 10 requests/second. Free from NCBI. Leave "
       "blank to use the value in .env, which is never shown here or recorded in a run."),

    # ---- STRING ----------------------------------------------------------
    _f("string_min_score", "STRING_MIN_SCORE", "STRING",
       "Minimum interaction score", "number",
       "STRING confidence cutoff for protein interaction partners. 700 is "
       "'high confidence'; 900 is 'highest'.",
       minimum=0, maximum=1000, step=50),
    _f("string_limit", "STRING_LIMIT", "STRING", "Max partners per gene", "number",
       "Cap on interaction partners fetched per target.",
       minimum=0, maximum=500, step=10),

    # ---- GTEx safety -----------------------------------------------------
    _f("gtex_vital_tpm_threshold", "GTEX_VITAL_TPM_THRESHOLD", "GTEx safety",
       "Tier 1 threshold (vital organs, TPM)", "number",
       "Expression above this in any vital organ (brain, heart, liver, kidney, "
       "lung, adrenal) raises a hard safety flag.",
       minimum=0.0, maximum=100.0, step=0.5),
    _f("gtex_tier1_penalty", "GTEX_TIER1_PENALTY", "GTEx safety",
       "Tier 1 score multiplier", "number",
       "What a tier-1 flagged target's final score is multiplied by. Deprioritizes "
       "rather than eliminates.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("gtex_tpm_threshold", "GTEX_TPM_THRESHOLD", "GTEx safety",
       "Tier 2 threshold (other tissues, TPM)", "number",
       "Expression above this in a secondary tissue counts toward a soft flag.",
       minimum=0.0, maximum=100.0, step=0.5),
    _f("gtex_tier2_min_tissues", "GTEX_TIER2_MIN_TISSUES", "GTEx safety",
       "Tier 2 minimum tissues", "number",
       "How many secondary tissues must be over the threshold to raise a soft flag.",
       minimum=1, maximum=20, step=1),
    _f("gtex_tier2_penalty", "GTEX_TIER2_PENALTY", "GTEx safety",
       "Tier 2 score multiplier", "number",
       "Applied when tier 2 trips but tier 1 does not.",
       minimum=0.0, maximum=1.0, step=0.05),

    # ---- CellxGene -------------------------------------------------------
    # ---- Extra data sources (report-only; all off by default) --------------
    _f("enable_cbioportal", "ENABLE_CBIOPORTAL", "Extra data sources",
       "Add cBioPortal alteration data", "checkbox",
       "Adds per-gene alteration frequency and gene-pair co-occurrence / mutual "
       "exclusivity from one cBioPortal study to the report. Does not change the "
       "ranking."),
    _f("cbioportal_study", "CBIOPORTAL_STUDY", "Extra data sources",
       "cBioPortal study ID", "text",
       "Exactly one study, e.g. nbl_target_2018_pub. Required when cBioPortal is on.",
       suggestions=("nbl_target_2018_pub", "rms_nih_2014")),
    _f("cbioportal_molecular_profiles", "CBIOPORTAL_MOLECULAR_PROFILES",
       "Extra data sources", "Alteration types", "text",
       "Comma-separated: MUTATION_EXTENDED and/or COPY_NUMBER_ALTERATION."),
    _f("cbioportal_min_profiled_samples", "CBIOPORTAL_MIN_PROFILED_SAMPLES",
       "Extra data sources", "Minimum shared samples per gene pair", "number",
       "A gene pair is only tested when at least this many patients were profiled "
       "for both genes.", minimum=1, maximum=10000, step=1),
    _f("cbioportal_fdr_threshold", "CBIOPORTAL_FDR_THRESHOLD", "Extra data sources",
       "False discovery rate cutoff", "number",
       "Gene pairs at or below this Benjamini-Hochberg q-value are flagged.",
       minimum=0.001, maximum=0.5, step=0.01),
    _f("cbioportal_hypermutation_tmb", "CBIOPORTAL_HYPERMUTATION_TMB",
       "Extra data sources", "Hypermutation sensitivity cutoff (TMB)", "number",
       "Above 0, the report adds a second, clearly labeled analysis that leaves out "
       "samples above this mutation burden. 0 = off. The main analysis is never "
       "filtered.", minimum=0, maximum=500, step=1),
    _f("enable_depmap", "ENABLE_DEPMAP", "Extra data sources",
       "Add DepMap gene essentiality", "checkbox",
       "Adds how strongly cancer cell lines depend on each gene, in the disease's "
       "own lineage and in others. The first run downloads several hundred MB. "
       "Does not change the ranking."),
    _f("depmap_release", "DEPMAP_RELEASE", "Extra data sources", "DepMap release",
       "text", "Pinned release name, e.g. DepMap Public 24Q4.",
       suggestions=("DepMap Public 24Q4",)),
    _f("depmap_dir", "DEPMAP_DIR", "Extra data sources", "DepMap download folder",
       "text", "Where DepMap files are stored after the first download."),
    _f("depmap_dependency_threshold", "DEPMAP_DEPENDENCY_THRESHOLD",
       "Extra data sources", "Dependency cutoff (Chronos score)", "number",
       "A cell line counts as dependent on a gene below this score. -0.5 is common; "
       "-1 is the typical effect of a core essential gene.",
       minimum=-3, maximum=0, step=0.1),
    _f("depmap_lineage_map", "DEPMAP_LINEAGE_MAP", "Extra data sources",
       "Disease to DepMap lineage", "text",
       "Which DepMap lineages count as the disease, e.g. "
       "neuroblastoma=Neuroblastoma; separate diseases with ';' and labels with '|'."),
    _f("enable_chembl", "ENABLE_CHEMBL", "Extra data sources",
       "Add ChEMBL compound activity", "checkbox",
       "Adds measured small-molecule activity against each gene's protein. Few "
       "records is normal for antibody targets. Does not change the ranking."),
    _f("chembl_min_pchembl", "CHEMBL_MIN_PCHEMBL", "Extra data sources",
       "Minimum potency (pChEMBL)", "number",
       "6 means 1 micromolar or better.", minimum=4, maximum=11, step=0.5),
    _f("chembl_min_assay_confidence", "CHEMBL_MIN_ASSAY_CONFIDENCE",
       "Extra data sources", "Minimum assay confidence", "number",
       "9 keeps only assays on this exact protein; 8 also keeps assays on a "
       "closely related protein, labeled as such.", minimum=8, maximum=9, step=1),
    _f("enable_clinical_trials", "ENABLE_CLINICAL_TRIALS", "Extra data sources",
       "Add clinical trials", "checkbox",
       "Adds ClinicalTrials.gov studies mentioning each gene in the disease. Does "
       "not change the ranking."),
    _f("clinical_trials_max_results", "CLINICAL_TRIALS_MAX_RESULTS",
       "Extra data sources", "Trials per search", "number",
       "When a search matches more, the report says it is showing a partial list.",
       minimum=1, maximum=100, step=1),
    _f("enable_surface_evidence", "ENABLE_SURFACE_EVIDENCE", "Extra data sources",
       "Add surface-protein evidence", "checkbox",
       "Adds membrane topology (UniProt), tissue staining (Human Protein Atlas) and "
       "mass-spectrometry surface detection in cell lines (CSPA). Does not change the "
       "ranking."),
    _f("enable_claim_provenance", "ENABLE_CLAIM_PROVENANCE", "Extra data sources",
       "Record claim provenance", "checkbox",
       "Writes claim_provenance.json: each annotation claim with the extraction it came "
       "from and the source passages that contain it. Deterministic, no model calls. "
       "A match is not a verification. Does not change the annotations or the ranking."),
    _f("hpa_release", "HPA_RELEASE", "Extra data sources",
       "Human Protein Atlas release", "text",
       "The run fails this source rather than mix releases if HPA serves another one."),
    # ---- Target discovery ---------------------------------------------
    _f("enable_discovery", "ENABLE_DISCOVERY", "Target discovery",
       "Find candidate targets automatically", "checkbox",
       "Instead of your gene list, pull candidates for the disease from Open Targets "
       "(genetics, somatic mutations, expression, animal models — each ranked on its "
       "own evidence) and annotate them. Every candidate's outcome is recorded."),
    _f("discovery_channels", "DISCOVERY_CHANNELS", "Target discovery",
       "Evidence types to search", "text",
       "Comma-separated Open Targets evidence types."),
    _f("discovery_limit_per_channel", "DISCOVERY_LIMIT_PER_CHANNEL", "Target discovery",
       "Candidates per evidence type", "number",
       "Top candidates taken from each evidence type before combining.",
       minimum=1, maximum=100, step=1),
    # ---- Adaptive investigation (report-only) ---------------------------
    _f("enable_adaptive_loop", "ENABLE_ADAPTIVE_LOOP", "Adaptive investigation",
       "Let the pipeline dig deeper where useful", "checkbox",
       "After a gene is ranked, decide whether extra report detail is worth fetching "
       "(more abstracts, wider trial lists, related compound assays). Never changes "
       "the ranking."),
    _f("adaptive_policy", "ADAPTIVE_POLICY", "Adaptive investigation", "Who decides",
       "text", "'llm' asks the decision model; 'rules' uses fixed rules (no extra "
       "model calls).", suggestions=("llm", "rules")),
    _f("adaptive_judge_model", "ADAPTIVE_JUDGE_MODEL", "Adaptive investigation",
       "Decision model", "text", "Model that decides what to investigate.",
       suggestions=MODEL_SUGGESTIONS),
    _f("adaptive_max_passes", "ADAPTIVE_MAX_PASSES", "Adaptive investigation",
       "Rounds per gene", "number", "Maximum decide-and-fetch rounds for one gene.",
       minimum=1, maximum=5, step=1),
    _f("adaptive_call_timeout_s", "ADAPTIVE_CALL_TIMEOUT_S", "Adaptive investigation",
       "Decision timeout (seconds)", "number",
       "Each decision call gives up after this long.", minimum=5, maximum=600, step=5),
    _f("adaptive_call_retries", "ADAPTIVE_CALL_RETRIES", "Adaptive investigation",
       "Decision retries", "number", "Retries for a failed decision call.",
       minimum=0, maximum=3, step=1),
    _f("adaptive_run_budget_calls", "ADAPTIVE_RUN_BUDGET_CALLS", "Adaptive investigation",
       "Decision calls per run", "number",
       "Total decision calls allowed across all genes (retries count).",
       minimum=1, maximum=1000, step=1),
    _f("adaptive_precheck_confidence", "ADAPTIVE_PRECHECK_CONFIDENCE",
       "Adaptive investigation", "Skip when confidence is at least", "number",
       "Genes at or above this confidence with two or more sources skip the decision "
       "entirely.", minimum=0.5, maximum=1.0, step=0.05),
    _f("enable_cellxgene", "ENABLE_CELLXGENE", "CellxGene",
       "Use single-cell expression", "checkbox",
       "Grounds cell-type claims in measured CellxGene Census data. Turning it off "
       "makes runs faster but drops the cellxgene score."),
    _f("auto_census_tissue", "AUTO_CENSUS_TISSUE", "CellxGene",
       "Pick tissues automatically", "checkbox",
       "Chooses the most relevant tissues for the disease context. Turn off to use "
       "the manual list below."),
    _f("census_tissue", "CENSUS_TISSUE", "CellxGene", "Manual tissue list", "text",
       "Comma-separated, e.g. 'adrenal gland, central nervous system'. Leave blank "
       "to let the disease context choose the tissues.",
       blank_when_unset=True),
    _f("census_tissue_max", "CENSUS_TISSUE_MAX", "CellxGene",
       "Max tissues", "number",
       "Cap on the auto-derived ranked tissue set.",
       minimum=1, maximum=10, step=1),
    _f("census_min_cells", "CENSUS_MIN_CELLS", "CellxGene",
       "Minimum cells per cell type", "number",
       "Cell types with fewer cells than this are ignored as too sparse.",
       minimum=1, maximum=10000, step=10),
    _f("census_version", "CENSUS_VERSION", "CellxGene", "Census version", "text",
       "Which CellxGene Census release to query."),
    _f("census_tissue_model", "CENSUS_TISSUE_MODEL", "CellxGene",
       "Tissue-selection model", "text",
       "One cached call per disease context.",
       suggestions=MODEL_SUGGESTIONS),
    _f("refresh_census_tissue", "REFRESH_CENSUS_TISSUE", "CellxGene",
       "Rebuild tissue cache", "checkbox",
       "Regenerate the cached tissue set even if one exists."),
    _f("census_cache_dir", "CENSUS_CACHE_DIR", "CellxGene",
       "Expression cache directory", "text",
       "Where downloaded per-gene expression is cached."),
    _f("census_tissue_cache_dir", "CENSUS_TISSUE_CACHE_DIR", "CellxGene",
       "Tissue cache directory", "text",
       "Where the derived tissue sets are cached."),

    # ---- Scoring weights -------------------------------------------------
    _f("weight_disease", "WEIGHT_DISEASE", "Scoring weights",
       "Disease relevance", "number",
       "How much the final ranking rewards evidence linking the gene to this disease.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("weight_betweenness", "WEIGHT_BETWEENNESS", "Scoring weights",
       "Network betweenness", "number",
       "Rewards genes that bridge otherwise separate parts of the network.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("weight_degree", "WEIGHT_DEGREE", "Scoring weights", "Network degree", "number",
       "Rewards genes with many connections.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("weight_cellxgene", "WEIGHT_CELLXGENE", "Scoring weights",
       "Single-cell expression", "number",
       "Rewards genes measurably expressed in the relevant cell types.",
       minimum=0.0, maximum=1.0, step=0.05),
    _f("weight_druggability", "WEIGHT_DRUGGABILITY", "Scoring weights",
       "Druggability", "number",
       "Rewards targets with tractability evidence or known drugs.",
       minimum=0.0, maximum=1.0, step=0.05),

    # ---- Pathway matching ------------------------------------------------
    _f("scoring_profile", "SCORING_PROFILE", "Scoring weights", "Scoring formula",
       "text", "baseline_v1 is the established formula. experimental_v2 adds "
       "essentiality and alteration terms and is for evaluation only.",
       suggestions=("baseline_v1", "experimental_v2")),
    _f("compare_scoring_profiles", "COMPARE_SCORING_PROFILES", "Scoring weights",
       "Also compare formulas", "text",
       "Comma-separated formulas to rank side by side (written to "
       "profile_comparison.tsv). Free: no extra downloads or model calls."),
    _f("network_centrality_edge_types", "NETWORK_CENTRALITY_EDGE_TYPES",
       "Scoring weights", "Connection types used for network scores", "text",
       "Comma-separated. Defaults to shared pathways, shared GO processes, direct "
       "interactions and STRING interactions. Types left out still appear in the "
       "network view but don't affect ranking."),
    _f("fuzzy_threshold", "FUZZY_THRESHOLD", "Pathway matching",
       "Name-match strictness", "number",
       "How close a pathway name must be to a canonical Reactome name to count as "
       "the same thing. Higher is stricter.",
       minimum=0, maximum=100, step=5),
    _f("auto_update_synonyms", "AUTO_UPDATE_SYNONYMS", "Pathway matching",
       "Learn new pathway synonyms", "checkbox",
       "After the run, folds this run's unmatched pathway names into the synonym "
       "map so the next run canonicalizes them."),
    _f("synonym_candidates", "SYNONYM_CANDIDATES", "Pathway matching",
       "Candidates per unmatched name", "number",
       "How many near-matches are offered to the model when learning synonyms.",
       minimum=1, maximum=50, step=1),
    _f("synonym_model", "SYNONYM_MODEL", "Pathway matching", "Synonym model", "text",
       "Used for synonym learning and gene-alias derivation.",
       suggestions=MODEL_SUGGESTIONS),

    # ---- Layout ----------------------------------------------------------
    _f("layout_seed", "LAYOUT_SEED", "Layout", "Layout seed", "number",
       "Fixed seed so the network plot looks the same across runs.",
       minimum=0, maximum=999999, step=1),
    _f("layout_k", "LAYOUT_K", "Layout", "Node spacing", "number",
       "Higher values spread the network plot out more.",
       minimum=0.1, maximum=20.0, step=0.1),

    # ---- Cache -----------------------------------------------------------
    _f("enable_cache", "ENABLE_CACHE", "Cache", "Reuse previous results", "checkbox",
       "Skips genes already computed under identical settings. Leave on unless you "
       "are deliberately testing a cold run."),
    _f("force_rerun", "FORCE_RERUN", "Cache", "Force full recompute", "checkbox",
       "Ignores every cache and re-fetches and re-extracts everything. Slow and "
       "costs the most."),
    _f("force_remerge", "FORCE_REMERGE", "Cache", "Force re-merge only", "checkbox",
       "Replays merging from cached extractions — no new fetches or extraction "
       "calls. Much cheaper than a full recompute. Ignored if the above is set."),
    _f("force_refetch_sources", "FORCE_REFETCH_SOURCES", "Cache",
       "Force re-fetch of source data", "checkbox",
       "Re-downloads PubMed/UniProt/OpenTargets/STRING/CellxGene data. Extraction "
       "and merging are reused if the downloaded content turns out unchanged."),
    _f("prune_cache", "PRUNE_CACHE", "Cache", "Clean up old cache", "checkbox",
       "Deletes shared cache entries older than the maximum cache age below. "
       "Each run keeps its own copy of the evidence it used, so this never "
       "affects past runs."),
    _f("cache_max_age_days", "CACHE_MAX_AGE_DAYS", "Cache", "Maximum cache age (days)",
       "number", "Shared cache entries older than this are deleted when cleanup runs.",
       minimum=1, maximum=3650, step=1),
    _f("refusal_max_attempts", "REFUSAL_MAX_ATTEMPTS", "Models",
       "Attempts before a refusal is left for review", "number",
       "If the model declines a request, it is retried on later runs up to this "
       "many attempts in total, then left for a person to review.",
       minimum=1, maximum=5, step=1),
    _f("llm_effort", "LLM_EFFORT", "Models", "Reasoning effort", "select",
       "How hard newer models think before answering. Blank uses the model's "
       "default. Lower is cheaper and faster; only sent to models that support it.",
       choices=("", "low", "medium", "high", "xhigh", "max")),
    _f("thinking_headroom_tokens", "THINKING_HEADROOM_TOKENS", "Models",
       "Extra tokens for model thinking", "number",
       "Added to the reply limit for models that think before answering (the 5.5 "
       "family), so their thinking can't cut the annotation short.",
       minimum=0, maximum=64000, step=1000),
    _f("refusal_fallback_model", "REFUSAL_FALLBACK_MODEL", "Models",
       "Fallback model for declined requests", "text",
       "If a model declines a request, send it once to this model instead. Leave "
       "blank for no fallback. The report records which model answered.",
       suggestions=MODEL_SUGGESTIONS),
    _f("confidence_threshold_by_model", "CONFIDENCE_THRESHOLD_BY_MODEL", "Models",
       "Confidence cutoff per model", "text",
       "Models score their own confidence differently, so one cutoff can drop good "
       "extractions. Format: model=value, comma-separated, e.g. "
       "claude-sonnet-5-5=0.45. Models not listed use the main cutoff."),
    _f("cache_dir", "CACHE_DIR", "Cache", "Cache directory", "text",
       "Shared across runs, so caching survives from one run to the next."),

    # ---- App-managed -----------------------------------------------------
    _f("run_dir", "RUN_DIR", "Managed by the app", "Run directory", "text",
       "Assigned automatically: each run gets its own timestamped folder."),
    _f("gene_list", "GENE_LIST", "Managed by the app", "Gene list file", "text",
       "Written into the run's own folder from the gene list you enter above, so "
       "each run keeps an immutable copy of its input."),
)

FIELDS_BY_NAME = {f.name: f for f in FIELDS}


def config_field_names() -> set[str]:
    """Every field name on PipelineConfig — the set the form must cover."""
    return {f.name for f in dataclasses.fields(PipelineConfig)}


def to_env_value(field: FormField, value) -> str:
    """Render a form value as the string the pipeline's env var expects."""
    if field.widget == "checkbox":
        return "true" if value in (True, "true", "on", 1, "1") else "false"
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(v) for v in sorted(value))
    if isinstance(value, dict):  # model=value pairs (src/config.parse_model_floats)
        return ",".join(f"{k}={v}" for k, v in sorted(value.items()))
    return str(value)


def effective_defaults() -> dict[str, str]:
    """Current effective value of every field, as a display string.

    Built from a fresh ``PipelineConfig()`` so it reflects the user's ``.env``
    and the dataclass defaults — what the run would use if they changed nothing.
    ``run_dir`` is excluded from that snapshot: instantiating the config mints a
    new timestamp, which would be misleading in a form.
    """
    cfg = PipelineConfig()
    out: dict[str, str] = {}
    for field in FIELDS:
        if field.name == "run_dir":
            out[field.name] = "(assigned per run)"
            continue
        if field.blank_when_unset and os.getenv(field.env) is None:
            out[field.name] = ""
            continue
        if field.name in CREDENTIAL_FIELDS:
            # Never sent to the browser. Blank means "use .env": the form only
            # sends a field the user changed.
            out[field.name] = ""
            continue
        out[field.name] = to_env_value(field, getattr(cfg, field.name))
    return out


def api_key_status() -> dict[str, object]:
    """Whether an Anthropic API key is visible, and a masked hint if so.

    ANTHROPIC_API_KEY is not a PipelineConfig field — the SDK reads it directly
    in ``src/llm.py`` — but a run cannot work without it, and someone who does
    not use a terminal has no other way to find that out.
    """
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        return {"set": False, "hint": ""}
    return {"set": True, "hint": f"{key[:7]}…{key[-4:]}" if len(key) > 15 else "set"}

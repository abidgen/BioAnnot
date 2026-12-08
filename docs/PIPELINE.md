# Pipeline Analysis & Internals

A deep reference for how the annotation pipeline actually works — the per-stage logic, the
scoring model, the caching machinery, and (importantly) the **caveats** that affect how the
outputs should be read. For setup and a quick tour see [`README.md`](../README.md); this
document is the "what it really does and where it bends" companion.

---

## 1. What the pipeline computes

Given a list of gene symbols, the pipeline produces, per gene, a single reconciled annotation
record (functions, cellular states, pathways, disease associations, interactors, druggability
notes, confidence) enriched with database-backed signals (STRING PPIs, a GTEx normal-tissue
safety flag, CellxGene single-cell expression), then builds a NetworkX graph and ranks the
genes by a composite prioritization score.

Two ideas run through everything:

- **LLM where judgement is needed, lookups where facts exist.** Extraction and merge use the
  Anthropic API with structured outputs; STRING / GTEx / CellxGene are deterministic lookups that
  bypass the LLM and attach directly to the record.
- **Disk is the source of truth.** Every stage writes to the run's timestamped directory,
  `outputs/runs/{timestamp}/` (with `outputs/latest` pointing at it). Re-runs resume from a
  five-layer cache — shared across runs under `outputs/cache/`, outside the per-run directory —
  rather than recomputing.

---

## 2. End-to-end flow

```
inputs/target_genes.txt   ─┐
refs/reactome_pathways.txt │  loaded once
refs/pathway_synonyms.json ┘
        │
        ▼  per gene, concurrency = SEMAPHORE_LIMIT (default 3), with retry + error isolation
┌────────────────────────────────────────────────────────────────────────┐
│ run_gene(gene)                                                         │
│   1. assembly (lookup_key, deps valid) ── HIT ▶ return  (genes_cached) │
│   2. FETCH via snapshots (identity first) — cached per source          │
│   3. EXTRACT per source — cached per rendered request                  │
│        PubMed → UniProt → OpenTargets ▶ LLM extract per source         │
│   4. confidence gate (applied here, not at extract time)               │
│   5. MERGE  (LLM for ≥2 sources; local for 1) ▶ pathway canonicalize   │
│   6. ENRICH  STRING + GTEx safety + CellxGene                          │
│   7. write final cache; append to annotations.jsonl  (genes_succeeded) │
└────────────────────────────────────────────────────────────────────────┘
        │  all genes complete
        ▼
  prune_stale_cache → final_annotations.json
        ▼
  build_target_network → compute_priority_scores → prioritized_targets.tsv + .gpickle
        ▼
  (optional) AUTO_UPDATE_SYNONYMS → run report
```

`pipeline.py` orchestrates this; `batch_pipeline.py` is a Batch-API variant for ≥50 genes
(see [§9](#9-known-gaps--differences)). (In step 5 the merge is followed by
`reconcile_pathways` — the five-tier structured routing, §3.5 — and step 6 also attaches
OpenTargets **tractability** and **known drugs**, §3.6.)

**Reports & artifacts (auto-run at the end of `main()`, best-effort).** After the TSV
and gpickle are written, the pipeline runs three post-processors — each also runnable
standalone against an existing run (`outputs/latest` / `RUN_DIR`):
- `visualize_network.py` → `plots/` (target network with edges by type incl. GO-BP,
  STRING omitted; score breakdown; **five-tier provenance** pathway heatmap; CellxGene).
- `scripts/export_cytoscape.py` → `target_network_cytoscape.{json,cx2}` (full +
  targets-only; retains all edge types, including STRING).
- `scripts/generate_report.py` → the self-contained `<run>/bioannot_report.html`: five
  tabs (Genes, Priority Ranking, interactive D3 Network Graph, base64 Plots, and a
  **Pathway Matrix** colored by the five provenance tiers with a solid-swatch legend,
  sticky header, `supporting_evidence` tooltips, and `DISEASE_CONTEXT`-aware labels).
  Each gene panel shows **three drug-info sections** — PubMed notes, OpenTargets
  tractability (scored), OpenTargets known drugs (listed). Offline except a D3 CDN load.

---

## 3. Stage logic

### 3.1 Fetch (`run_fetch_stage`)
- **PubMed**: ESearch for a **gene-anchored** query —
  `"({gene}[tiab] OR "alias"[tiab] … ) AND ({disease OR-clause})"` — where the aliases
  are the gene's auto-derived synonyms (`src/gene_aliases.py`) and the disease clause
  is built from `DISEASE_CONTEXT` + `DISEASE_TERMS`. `sort=relevance`, a
  `PUBMED_MAX_RESULTS` (50) candidate pool sliced to `PUBMED_EXTRACT_LIMIT` (20),
  validated to 7–8 digits, then EFetch abstracts. If the tight query under-fills, it
  backfills from a broader `{gene}[gene] AND (…)` query (on-target hits kept first).
  Missing abstracts are logged and skipped.
- **UniProt**: reviewed human entry (`gene_exact` + `organism_id:9606 + reviewed:true`) →
  function text, subcellular locations, GO terms, keywords.
- **OpenTargets**: GraphQL — resolve symbol → Ensembl ID, then function descriptions,
  pathways, top disease associations.

All fetchers are async with retry; a source with no entry returns `{}` and is simply dropped.

### 3.2 Extract (`run_extract_stage`)
One LLM call **per source** (`EXTRACTION_MODEL`, env-driven; currently
`claude-sonnet-4-6`) using **structured outputs** (`output_config.format`, the
`annotate_target` tool's schema), so output is always structured. No `temperature` is
sent — current models reject it. Refusal, truncation, missing output and schema failure
are raised as distinct errors (`src/llm.py`).
Input text is truncated to `EXTRACTION_MAX_WORDS` (default 5000). Every successful
per-source extraction is returned **unfiltered** and persisted to
`{run}/raw/{gene}_raw.json` for provenance.

**Pathways are grounded selection, not free generation.** The PubMed extraction is
handed a **candidate set** — OpenTargets Reactome pathways + UniProt GO
biological-process terms — and must return only the candidates the abstracts
implicate, each with a `supporting_evidence` quote (a pathway named outside the
candidate set is allowed only when the text names it explicitly). UniProt/OpenTargets
extractions are disease-agnostic and their LLM-guessed pathways are dropped —
OpenTargets pathways and tractability, and UniProt GO-BP terms, are routed
**structurally** (see §3.5–3.6) rather than re-read by the model.

> PMIDs are only ever passed through from the validated fetcher list — the model is never
> trusted to produce citations.

### 3.3 Confidence gate (in `run_gene`, at consumption)
Sources below `CONFIDENCE_THRESHOLD` (default 0.65) are dropped **here**, not at extract time.
Models rate their own confidence on different scales, so `CONFIDENCE_THRESHOLD_BY_MODEL` (e.g. `claude-sonnet-5-5=0.45`) overrides the cutoff per model, keyed on the model that *served* each extraction (`pipeline.gate_sources`, shared with the batch path). Empty by default.
This is deliberate: the raw cache stores the *unfiltered* extractions, so changing the
threshold takes effect on a re-merge (it is part of `full_key`) without re-extracting. See
[§5](#5-five-layer-cache).

### 3.4 Merge (`merge_annotations`)
- **Single source** → returned directly (no LLM call), with pathway canonicalization applied.
- **Multiple sources** → one LLM call (`MERGE_MODEL`, default `claude-sonnet-4-6`) via
  structured outputs against the same schema, reconciling conflicts by evidence strength and
  source priority
  (UniProt > OpenTargets > PubMed for function; Reactome > OpenTargets > PubMed for pathways),
  unioning interactors, and noting context-dependence for conflicting disease roles.
- After the model returns, pathway names are canonicalized and `source_pmids` are **unioned
  from the input sources** (the tool schema has no PMID field, preventing fabricated cites).

### 3.5 Pathway canonicalization (`src/pathways.py`)
Each pathway name is resolved against the Reactome reference in priority order:
1. **exact** — normalized (lowercase, trimmed, Reactome `(R-HSA-…)` suffix stripped);
2. **synonym** — `refs/pathway_synonyms.json` (informal → canonical, validated on load);
3. **fuzzy** — `rapidfuzz token_sort_ratio ≥ FUZZY_THRESHOLD` (default 85), **gene-token
   guarded** to reject high-scoring wrong-gene siblings (e.g. "Signaling by BRCA1 mutants" vs
   "…AMER1 mutants");
4. otherwise → kept with a `NON-CANONICAL: ` prefix.

`scripts/build_synonyms.py` grows the synonym map offline (local-first; LLM only for genuinely
ambiguous names), optionally triggered after each run via `AUTO_UPDATE_SYNONYMS`.

**Structured routing + five-tier provenance** (`src/merger.py:reconcile_pathways`, run
after the merge). Fuzzy canonicalization above applies only to **`literature_only`**
names (free text from the abstracts). The two structured sources — OpenTargets
(Reactome stable IDs) and UniProt GO-BP (GO IDs) — are matched by **ID, never name**,
so they never need fuzzy resolution and are never flagged `NON-CANONICAL:`. Every
pathway lands in one of five tiers, written to `pathway_details` (name, `reactome_id`,
`go_id`, `provenance`, `supporting_evidence`):

| provenance | source | literature-confirmed? | feeds network? |
|---|---|---|---|
| `structured_supported` | OpenTargets (Reactome ID) | yes (quote) | ✅ |
| `structured_unsupported` | OpenTargets (Reactome ID) | no | ❌ audit only |
| `go_supported` | UniProt GO-BP (GO ID) | yes (quote) | ✅ |
| `go_unsupported` | UniProt GO-BP (GO ID) | no | ❌ audit only |
| `literature_only` | named in abstracts, in neither source | yes (quote) | ✅ |

Only the three literature-grounded tiers populate the flat `pathways` list (and hence
the network); the two `*_unsupported` tiers are retained for audit but withheld from
scoring. This drove the run NON-CANONICAL rate to ~0%.

### 3.6 Enrich (`run_enrich_stage`) — all non-LLM
- **STRING**: high-confidence partners (`combined_score ≥ STRING_MIN_SCORE`, default 700),
  attached as `string_interactors`.
- **GTEx safety** (two-tier): tier 1 sets `tier1_flag` when median TPM exceeds
  `GTEX_VITAL_TPM_THRESHOLD` (default 5) in **any** vital organ (brain, heart, liver, kidney,
  lung, adrenal); tier 2 sets `tier2_flag` when TPM exceeds `GTEX_TPM_THRESHOLD` (default 10)
  in ≥ `GTEX_TIER2_MIN_TISSUES` (default 2) secondary tissues. Records `safety_flag`,
  `tier1_flag`, `tier2_flag`, `tier1_high_tissues`/`tier2_high_tissues`, `max_vital_tpm`,
  `max_tpm`, the per-tier `safety_penalty` (0.60 / 0.80 / 1.0), and a review note.
- **CellxGene** (`ENABLE_CELLXGENE`): mean expression per cell type in `CENSUS_TISSUE` (cell
  types below `CENSUS_MIN_CELLS` dropped); attaches `cellxgene_expression` and unions the top 5
  cell types into `cellular_states` with a `CellxGene: ` prefix.

Two further OpenTargets signals are routed **structurally** in `run_gene` (not the
enrich stage, but likewise non-LLM), from the cached OpenTargets payload:
- **Tractability** (`src/tractability.py`): the applicable tractability buckets,
  reduced to a `[0,1]` `score` by strongest evidence bucket (approved drug 1.0 →
  clinical → structural/pocket → family/accessibility), attached as `tractability`
  (score, top_bucket, modalities, buckets). This is the composite's druggability term.
- **Known drugs** (`drugAndClinicalCandidates`): actual therapies (name, modality,
  max clinical stage), attached as `known_drugs` — display-only, listed in the report.

### 3.6b Report stage (`run_report_stage`) — report-only, never scored
cBioPortal, DepMap, ChEMBL and ClinicalTrials.gov ([`AGENTIC.md`](AGENTIC.md#report-only-sources-steps-23)),
and **surface evidence** (`ENABLE_SURFACE_EVIDENCE`, default off; V2 Phase 2).

Surface evidence comes from three snapshots: UniProt topology, Human Protein Atlas v26 XML
(fail-closed on release), and CSPA 2015 mass spectrometry (pinned by SHA-256). They yield
four separate fields:
- `membrane_localization`
- `extracellular_accessibility`
- `tissue_protein_expression`
- `verified_surface_expression`

Each observation carries its provenance and biological context. A field's `status` records
acquisition only; the biological reading is `surface_evidence.interpretation`. The
statuses live in `surface_evidence.source_status`, not in the scored `evidence_status`.
No LLM call.

Sources: UniProt (CC BY 4.0), HPA (CC BY 4.0) and CSPA (Bausch-Fluck et al., PLoS One
2015, CC0). Validation: `docs/experiments/2026-12-phase2/results.md`.

### 3.6c Claim provenance (`src/claims.py`) — report-only, after scoring
Flag: `ENABLE_CLAIM_PROVENANCE`, default off. V2 Phase 4A.

What it does:
- Splits each merged record into claims:
  - functions;
  - cellular states;
  - diseases;
  - interactors;
  - druggability sentences;
  - `pathway_details`.
- Gives each claim an ID: `cl_` plus a hash of gene, field and normalized text. List positions are stored separately.
- Records four separate things for each claim:
  - **extraction lineage:** which stored extraction holds the claim. Sources are recovered by re-rendering the request hashes offline.
  - **merge lineage**;
  - **candidate source spans:** every candidate is kept, ambiguous ones included;
  - **`verification: null`**.

Output:
- `<run>/claim_provenance.json`.
- The `claims/` cache layer, keyed on:
  - record content;
  - source snapshot hashes;
  - extraction hashes;
  - the abstract text shown to the extractor;
  - disease context;
  - schema and rules version.

It makes no LLM or network call. It never touches records, scored fields, rankings or decision keys.

A match means the text occurs in the source, not that the source supports the claim. Abstract titles were never shown to the extractor, so they are recorded as `cached_metadata_not_shown` and never counted.

Validation: `docs/experiments/2026-12-phase4a/results.md`.

### 3.7 Network & scoring (`src/network.py`)
A `MultiDiGraph` (so typed edges coexist) with target nodes carrying the full annotation, plus
STRING satellite interactor nodes. Edge types: `pathway_comembership` (≥1 shared
Reactome/literature pathway), `go_bp_comembership` (≥1 shared UniProt GO-BP term — split
out of the pathway edge; the split is **score-neutral** since centrality uses the
collapsed graph), `direct_interaction` (gene → named LLM interactor that is also a
node), and `string_interaction` (weighted by combined score). Centrality is computed on
an **undirected, simple projection** `nx.Graph(G)` so direction and parallel edges don't
distort it; only target nodes are scored.

---

## 4. The composite score

```
composite = ( w_betweenness · betweenness
            + w_degree      · degree
            + w_disease     · min(disease_score, 1.0)
            + w_druggability· druggability_score
            + w_cellxgene   · cellxgene_score )
          × confidence × safety_penalty
```

| Term | How it's computed | Default weight |
|---|---|---|
| `betweenness` | normalized betweenness centrality on the undirected projection | `0.25` |
| `degree` | degree centrality (undirected projection) | `0.15` |
| `disease_score` | Σ over disease associations whose name matches a scoring term: strong 1.0 / moderate 0.5 / weak 0.2. **Capped at 1.0 in the composite**, reported uncapped in the TSV | `0.35` |
| `druggability_score` | OpenTargets **tractability** score `[0,1]` (graded by strongest evidence bucket); falls back to `0.2` for a non-empty PubMed `druggability_notes`, else `0.0` | `0.10` |
| `cellxgene_score` | `1.0` if ≥3 measured cell types, `0.5` if ≥1, else `0.0` | `0.15` |

The five weights live in `config` and are **validated to sum to 1.0 at startup**.
`confidence` is the merged record's confidence (0–1). `safety_penalty` is the two-tier GTEx
multiplier — `GTEX_TIER1_PENALTY` (0.60) for a tier-1 vital-organ flag, `GTEX_TIER2_PENALTY`
(0.80) for a tier-2-only flag, else 1.0 — a deprioritization, never elimination.

---

## 5. Five-layer cache

Superseded the two-layer raw/final cache. Source snapshots, one record per
extraction and merge call (keyed on the rendered request), and a per-gene assembly
served only when every consumed dependency is still fresh and content-identical. Run
counters: `genes_cached` (assembly hit), `genes_remerged` (shown as *Reassembled*:
all sources and extractions reused), `genes_succeeded` (something fetched or extracted
live). Full reference: [`AGENTIC.md`](AGENTIC.md#cache-step-1b).

## 6. Run accounting

Outcome counters are **disjoint**: `Total = Succeeded + Cached + Remerged + Failed`.
- `genes_succeeded` — ran the **full** fetch+extract+merge+enrich chain.
- `genes_cached` — final-cache hit (no work).
- `genes_remerged` — raw-cache hit (merge+enrich replayed, no fetch/extract).
- `genes_failed` — raised a retryable error past all retries (error-isolated, excluded).

The boxed run report also tracks LLM calls, token usage (incl. prompt-cache reads), estimated
cost, the `NON-CANONICAL` ratio, the `Cache pruned: X raw, Y final` line (only when > 0), and
runtime. Concurrency uses `asyncio.Semaphore`; counter increments are safe because asyncio is
single-threaded and no `await` splits an increment.

Alongside the tqdm bar, each gene transition is logged as a machine-readable line:

```
PROGRESS gene=MYCN status=running done=0 total=4
PROGRESS gene=MYCN status=cached  done=1 total=4
```

`status` is `running` / `done` / `cached` / `failed`. tqdm writes to stderr with carriage
returns and is awkward to parse; these go through the normal log (stdout and `pipeline.log`),
which is what the browser launcher streams to drive its progress view. The bar now also
advances on a failed gene — previously a failure left it stalled, which read as a hang.

**Credentials never reach a log.** NCBI request URLs carry `api_key=` and `email=`, and
those URLs reappear in exception messages. `setup_logging` therefore keeps the `httpx`
and `httpcore` loggers at WARNING (no routine request-URL lines), and every handler uses
`src/redact.py:RedactingFormatter`, which replaces the values of `api_key`, `email`,
`token`, `access_token` and `authorization` (and any `sk-ant-` key) with `REDACTED` in
the whole formatted line, tracebacks included. `scripts/redact_logs.py FILE…` applies the
same redaction to existing logs in place.

---

## 7. Configuration surface

All read once into `src/config.py` (`PipelineConfig`, re-reads env on each instantiation).
Grouped: models (`EXTRACTION_MODEL`, `MERGE_MODEL`, `MAX_TOKENS`, `EXTRACTION_MAX_WORDS`);
pipeline (`CONFIDENCE_THRESHOLD`, `PUBMED_MAX_RESULTS`, `PUBMED_EXTRACT_LIMIT`,
`SEMAPHORE_LIMIT`, `LOG_LEVEL`); disease (`DISEASE_CONTEXT`, `DISEASE_TERMS`); STRING
thresholds; two-tier GTEx (`GTEX_VITAL_TPM_THRESHOLD`, `GTEX_TPM_THRESHOLD`,
`GTEX_TIER2_MIN_TISSUES`, `GTEX_TIER1_PENALTY`, `GTEX_TIER2_PENALTY`); CellxGene
(`ENABLE_CELLXGENE`, `CENSUS_*`); scoring weights; fuzzy/synonym (`FUZZY_THRESHOLD`,
`SYNONYM_*`, `AUTO_UPDATE_SYNONYMS`); report-only sources (`ENABLE_CBIOPORTAL`,
`ENABLE_DEPMAP`, `ENABLE_CHEMBL`, `ENABLE_CLINICAL_TRIALS`, `ENABLE_SURFACE_EVIDENCE`,
`HPA_RELEASE`); cache (`ENABLE_CACHE`, `CACHE_DIR`, `PRUNE_CACHE`,
`FORCE_RERUN`, `FORCE_REMERGE`); plot layout; and I/O paths (`GENE_LIST`, `RUN_DIR`). See the
README env table for defaults.

Every field is surfaced as a labelled form control by the browser launcher
(`webapp/schema.py`), which carries the group, help text, widget, and bounds that
`PipelineConfig` does not. `tests/test_webapp.py` asserts the two sets of field names are
identical, so adding a config field without form metadata fails the suite rather than
silently producing a setting nobody can reach.

Each run also writes its **resolved** configuration to `<run>/run_config.json` — captured
after `ensure_disease_terms()` and `ensure_census_tissue()` have settled, so it records what
the run actually used rather than the pre-derivation defaults.

`run_config.json` records an **allowlist** (`src/cache/fields.py:recordable_config`): every
field declared for a cache layer plus the run-control fields in `RECORDED_RUN_FIELDS`.
- **Never recorded:** the credentials in `CREDENTIAL_FIELDS` (`ncbi_email`, `ncbi_api_key`).
  `omitted_fields` lists the names left out.
- **Earlier runs:** until 2026-12-07 every field was recorded, credentials included.
  `scripts/sanitize_run_configs.py` removed them from the existing files. Each sanitized file
  carries a `sanitization` block: the removed names, the original file's SHA-256 and its
  original config hash. So the Phase 1 hashes stay verifiable.
- **Launcher:** serves `run_config.json` (single download and ZIP) from a credential-free
  copy, and never sends the NCBI values to the form.
- **No cache key involved:** the credentials were never in one; they are in `NO_CACHE_EFFECT`.

---

## 8. Caveats

These shape how outputs should be interpreted. Several were confirmed by live end-to-end runs.

1. **LLM non-determinism.** Extraction and merge are generative and no current model accepts
   `temperature`, so two cold runs on the same genes can differ — pathway sets, the
   `NON-CANONICAL` count, and occasionally the exact ranking. Grounded pathway selection (a
   fixed candidate set plus a required supporting quote) bounds the drift. In normal operation
   the cache freezes results — variance only appears when a stage actually re-runs (a
   `FORCE_RERUN`/`EXTRACT_PROMPT_VERSION` bump for extraction; any final-cache-invalidating
   change for merge). Treat any single cold run as one sample, not ground truth.
2. **"Re-merge" is not zero-cost for multi-source genes.** Canonicalization is local, but it
   runs *after* the merge LLM call, and merge calls the model for any gene with ≥2 sources (the
   common case). So a synonym-edit rerun re-bills merge tokens; only single-source genes
   re-canonicalize for free. It is still far cheaper than a full rerun (no fetch/extract).
3. **`AUTO_UPDATE_SYNONYMS` makes the cache take two runs to settle.** A run can rewrite the
   synonym map after writing its finals, which shifts `full_key`; the *next* run then re-merges
   and only the run after that hits the final cache cleanly. Pruning is sequenced before the
   rewrite to avoid deleting the current run's own finals.
4. **Final cache is checked before raw.** Corrupting a raw file while the final entry is warm
   has no effect — the final hit short-circuits. Exercising raw-layer behavior requires the
   final entry to miss first.
5. **Pruning only covers genes in the current list.** Remove a gene from
   `inputs/target_genes.txt` and its cache files are never pruned (they're orphaned, not
   scanned). Stale files for *listed* genes are pruned every run.
6. **CellxGene census cache ignores `CENSUS_VERSION`.** The per-gene census file is keyed by
   `{gene}_{tissue}` only. Changing `CENSUS_VERSION` invalidates the *final* cache (it's in
   `full_key`) but the enrich step reuses the **stale** census data on disk. Delete
   `refs/census_cache/` to truly re-pull a new version.
7. **CellxGene first run is slow/expensive.** An uncached tissue query scans millions of cells
   (~10–20 min/gene). Results cache per `(gene, tissue)`; set `ENABLE_CELLXGENE=false` to skip.
8. **Network centrality needs scale (≥ ~20 genes).** A 5-gene graph is too sparse for
   betweenness/degree to carry signal; the network terms of the composite are noisy at small N.
9. **`EXTRACT_PROMPT_VERSION` is a manual lever.** It is *not* derived from the prompt text — if
   you change the extractor prompt, schema or output protocol without bumping the constant,
   stale raw extractions are reused. Currently `"14"` (v14 = PubMed abstracts selected by
   relevance within the word budget, then rendered sorted by PMID so PubMed's unstable
   relevance order can't change the prompt; v13 = structured outputs with no `temperature`;
   see the changelog comment above `EXTRACT_PROMPT_VERSION` in `pipeline.py`).
10. **GTEx flags are a prompt for review, not a verdict.** High normal-tissue expression can be
    on-target biology (e.g. a tissue-specific TF like FOXF1 in lung). If the GTEx table can't
    be downloaded, the filter degrades to "no concern" (no flags) rather than failing.
11. **`disease_score` is uncapped in the TSV** but capped at 1.0 inside the composite — the two
    columns will disagree for highly-studied genes (e.g. TP53).
12. **`source_pmids` reflect inputs, not the merge model** (deliberate, to avoid fabricated
    citations) — they are the union of validated per-source PMIDs.
13. **Symbol resolution is HGNC-centric.** Non-canonical aliases may fail OpenTargets/STRING
    resolution and silently reduce a gene to fewer sources.
14. **Skipped genes fall outside the outcome buckets.** A gene with no source clearing the
    confidence gate returns `None` — it's neither succeeded, cached, remerged, nor failed, so
    `Total` can exceed the sum when skips occur.

---

## 9. Known gaps & differences

- **Batch mode parity.** `batch_pipeline.py` shares the cached extraction prompt but does
  **not** attach STRING/GTEx/CellxGene, so batch-built networks lack those edges, the safety
  penalty, and the `cellxgene_score` term.
- **No cross-config GC.** Pruning is per-listed-gene; there is no global sweep for files of
  genes no longer in the list.
- **Surface evidence limits.** CSPA covers 47 human samples from 2015 (mostly cell lines); not
  being detected there is `unavailable`, never negative. HPA IHC is normal tissue. No source
  measures antigen density or surface expression on the disease's own tumour cells; both are
  listed as open questions on every gene.
- **Cytoscape export is a script**, not a `network.py` function — `scripts/export_cytoscape.py`
  emits Cytoscape.js JSON + CX2 (full + targets-only).

---

## 10. Where to look in the code

| Concern | Location |
|---|---|
| Orchestration, cache, counters, report | `pipeline.py` |
| Config (all env vars, weight validation) | `src/config.py` |
| LLM call (structured outputs + prompt caching) | `src/llm.py` |
| Pathway exact/synonym/fuzzy + gene-token guard | `src/pathways.py` |
| Per-source extraction + tool schema | `src/extractor.py` |
| Multi-source merge + canonicalization | `src/merger.py` |
| Graph build + composite scoring | `src/network.py` |
| Fetchers | `src/fetchers/{pubmed,uniprot,opentargets,string_db,cellxgene}.py` |
| GTEx safety | `src/filters/gtex_safety.py` |
| Synonym builder / Cytoscape export | `scripts/` |
| Browser launcher (form, subprocess, history) | `webapp/` |
| Tests | `tests/` |

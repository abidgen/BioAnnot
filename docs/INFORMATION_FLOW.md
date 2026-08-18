# Information Flow — From Gene List to Ranked Targets

> A top-to-bottom trace of how data moves through the pipeline, followed
> end-to-end through **FOXF1** (with `TP53, EGFR, KRAS` as the rest of the run).
> The numbers are taken from that run's actual logs and output files.
>
> ⚠️ **This end-to-end trace is from an *earlier* run.** A few per-stage details
> reflect that run's older code — the PubMed query used the `[gene] AND (cancer OR
> tumor OR disease)` form (now gene-anchored `[tiab]` + aliases, see §1), and the
> safety penalty was a flat `×0.75` (now two-tier `×0.60`/`×0.80`, see §4a). The
> **mechanics described in prose are current**, and the
> [rhabdomyosarcoma example in §6](#worked-example--a-rhabdomyosarcoma-run-real-current-signals)
> shows current output (tractability, five-tier pathways, GO-BP edge).

---

## 0. The input

`inputs/target_genes.txt` — one HGNC symbol per line:

```
FOXF1
TP53
EGFR
KRAS
```

`load_gene_list()` strips blanks/comments and uppercases. The symbols are
processed concurrently (max 3 at a time, `asyncio.Semaphore(3)`).

The path is `GENE_LIST` (`config.gene_list`, default `inputs/target_genes.txt`).
Runs started from the browser launcher point it at a per-run copy inside the run's
own output directory, so a run's input is frozen alongside its results instead of
every run sharing one mutable file.

The rest of this document follows **FOXF1** end-to-end, then shows how the
**ranking** across the run's genes is computed.

---

## 1. Fetch — four public sources queried per gene

For each gene the pipeline fires off independent API calls. Here is exactly what
happened for FOXF1 (from `outputs/pipeline.log`):

| Source | Query sent | What came back |
|---|---|---|
| **PubMed** (Entrez) | `esearch` `term=FOXF1[gene] AND (cancer OR tumor OR disease)` *(older form; current is gene-anchored `[tiab]` + aliases — see intro)*, then `efetch` the abstracts | **20 PMIDs** → 20 abstracts (title + abstract + year + journal) |
| **UniProt** | `gene_exact:FOXF1 AND organism_id:9606 AND reviewed:true` | accession **Q12946**, 32 GO terms (incl. biological-process terms routed structurally), 1 subcellular location, function text |
| **OpenTargets** | GraphQL: resolve symbol → `ENSG00000103241`, then fetch target associations | **pathways** (Reactome IDs), **tractability**, **known drugs / clinical candidates**, disease associations, function descriptions |
| **STRING** | `interaction_partners?identifiers=FOXF1&species=9606&required_score=700` | **10 partners** (SHH 915, BMP4 886, GATA4 871, …) |

Two more data sources attach later (they don't go through the LLM):

- **GTEx** (`refs/gtex_median_tpm.gct.gz`) — normal-tissue expression for the safety filter.
- **CellxGene Census** — measured per-cell-type expression in lung tissue (170 cell types for FOXF1).

### PMID safety
PMIDs are passed through `validate_pmids()` (regex `^\d{7,8}$`). The log line
`search_pmids(FOXF1): 20 PMIDs after validation` confirms all 20 survived.
**The LLM never emits PMIDs** — they are attached programmatically downstream so
they cannot be hallucinated.

---

## 2. Extract — LLM turns free text into structured records

This is the core LLM step (`src/extractor.py` + `src/llm.py`). Each source's
text is sent **separately** to the model, producing one structured record per
source.

**What the LLM does:** it is given a single tool, `annotate_target`, and called
with `tool_choice={"type":"tool","name":"annotate_target"}` — this **forces** the
model to return a JSON object matching the schema (no free-text parsing). The
model fills in `functions`, `cellular_states`, `pathways`,
`disease_associations` (each with `role` + `evidence_strength`), `interactors`,
`druggability_notes`, and a `confidence` number.

**Pathways are grounded selection, not free generation.** For PubMed, the model is
given a **candidate set** — OpenTargets Reactome pathways + UniProt GO
biological-process terms — and returns only the candidates the abstracts implicate,
each with a `supporting_evidence` quote (schema `pathways` items are objects). This
is what stopped the extractor inventing generic pathways (e.g. "Immune System" for
CD276) from function-description prose. UniProt/OpenTargets extractions are
disease-agnostic and have their guessed pathways dropped — those sources' pathways
(and OpenTargets tractability / known drugs) are routed **structurally**, by ID, in
the merge/enrich steps.

- **Model:** `EXTRACTION_MODEL` (env-driven; currently `claude-sonnet-4-6`),
  requesting **`temperature=0`** — but `src/llm.py` retries without the param for a
  model that rejects it (e.g. `claude-opus-4-8`), so decoding is only
  near-deterministic on temp-0-capable models.
- **System prompt** (abridged): *"senior biomedical annotation scientist…
  extract only what the text states, do not import outside knowledge…
  use exact Reactome pathway names… never invent interactors or PMIDs."*
  The active `DISEASE_CONTEXT` is injected into the PubMed extraction so it stays
  on-topic (dropped for the disease-agnostic UniProt/OpenTargets extractions).
- **Truncation:** input text capped at `EXTRACTION_MAX_WORDS` (default 5000) to avoid context overflow.
- **Caching:** the static system block + tool schema are marked
  `cache_control: ephemeral`, so they're billed once and read from cache after.
  FOXF1 PubMed call logged: `input=6063 output=1104 cache_read=0 cache_created=1339`,
  then later calls show `cache_read=1339`.

### How confidence is measured (the key question)

`confidence` is **produced by the LLM itself**, not computed by code. The system
prompt gives the model an explicit rubric:

```
0.9–1.0  Multiple strong sources, consistent findings
0.7–0.9  Two or more sources, minor inconsistencies
0.5–0.7  Single source, or conflicting evidence
0.0–0.5  Weak/indirect evidence, or text only tangentially about the gene
```

The model judges *how well the supplied text supports a high-quality annotation
for this specific gene* and emits a single 0.0–1.0 number. It is told to prefer
**precision over recall** — return fewer items and a lower confidence rather than
padding a sparse record.

**FOXF1's three extracted records:**

| Source | confidence | functions | pathways | diseases |
|---|---|---|---|---|
| PubMed (20 rich abstracts) | **0.88** | 8 | 8 | 9 |
| UniProt (terse curated entry) | **0.55** | 7 | 2 | 1 |
| OpenTargets (associations only) | **0.55** | 2 | 2 | 10 |

The model rated the dense PubMed text high (0.88) and the thin UniProt/OpenTargets
text low (0.55) — exactly as the rubric intends.

Raw per-source records are saved to `{run}/raw/FOXF1_raw.json`, where `{run}` is this run's
timestamped directory `outputs/runs/{timestamp}/` (also reachable as `outputs/latest/`).

---

## 3. Filter — the confidence gate

`pipeline.py` keeps only sources at or above the threshold
(`CONFIDENCE_THRESHOLD = 0.65`):

```python
sources = [a for a in [pubmed_ann, uniprot_ann, ot_ann]
           if a and a.get("confidence", 0) >= config.confidence_threshold]
```

For **FOXF1**: PubMed (0.88) passes; UniProt (0.55) and OpenTargets (0.55) are
**dropped**. → **only 1 source survives.** This is why FOXF1's final record shows
`"source_count": 1`. If *zero* sources passed, the gene would be logged
(`No high-confidence sources for …`) and skipped entirely.

---

## 4. Merge — reconcile surviving sources into one record

`src/merger.py`, model **`claude-sonnet-4-6`** (cheaper; merge is easier than
extraction), again with the forced `annotate_target` tool, at **`temperature=0`** (greedy) so a
re-merge — which any final-cache-invalidating config change triggers — reconciles the same
sources the same way instead of drifting.

- **Single-source genes (like FOXF1):** no reconciliation needed — the merger
  short-circuits, returns the record with `source_count=1`, and just validates
  pathway names.
- **Multi-source genes:** the LLM applies the merge rules:
  - Include a pathway only if **≥2 sources agree** OR a single source rates
    confidence **≥ 0.85**.
  - Conflicting disease roles (oncogene vs tumor_suppressor) → note
    context-dependence, don't pick one.
  - Union interactors across sources.
  - **Merged confidence** = reliability-weighted average of source confidences
    (curated UniProt/OpenTargets weigh more than free-text PubMed), minus 0.1 per
    material conflict resolved, clamped to [0, 1].

### Pathway provenance (five tiers) + canonicity
After the merge, `src/merger.reconcile_pathways()` crosses the two **structured**
sources — OpenTargets (Reactome stable IDs) and UniProt GO-BP (GO IDs), matched by
**ID not name** — with the PubMed grounded selections, sorting every pathway into
five provenance tiers written to `pathway_details`:

| provenance | source | literature-confirmed? | feeds network? |
|---|---|---|---|
| `structured_supported` / `go_supported` | OpenTargets / UniProt GO-BP | yes (quote) | ✅ |
| `structured_unsupported` / `go_unsupported` | OpenTargets / UniProt GO-BP | no | ❌ audit only |
| `literature_only` | named in abstracts, in neither structured source | yes (quote) | ✅ |

The flat `pathways` list (and the network) is fed only the three literature-grounded
tiers; the two `*_unsupported` tiers stay in `pathway_details` for audit.

**Canonicity applies only to `literature_only` names** (free text from abstracts),
via `src/pathways.fuzzy_canonical()` — structured pathways carry an ID and are never
fuzzy-matched or flagged. `fuzzy_canonical` tries four tiers in order (method recorded
as `exact`/`synonym`/`fuzzy`/`non_canonical`):

1. **exact** — normalized match (lowercased, and a trailing Reactome
   `(R-HSA-…)` ID suffix is stripped first), returned in the reference's casing.
2. **synonym** — an informal→canonical map (`refs/pathway_synonyms.json`, built
   offline by `scripts/build_synonyms.py`), case-insensitive.
3. **fuzzy** — `rapidfuzz` token-sort ratio **≥ 85** (`fuzzy_threshold`), with a
   **gene-token guard** so e.g. "Signaling by EGFR" can't fuzzily collapse into
   "Signaling by ERBB2".
4. **non_canonical** — none matched → the bare name is **prefixed** (not dropped)
   with `NON-CANONICAL: `.

In FOXF1's final record, `JAK-STAT signaling` fell through to tier 4 →
`NON-CANONICAL: JAK-STAT signaling`, while `Signaling by WNT`, `Cellular
Senescence`, etc. resolved at tier 1 and were kept clean.

> **Reactome is a *reference*, not a fetched source here.** `src/fetchers/reactome.py`
> exists but is **not wired into `pipeline.py`** — the only Reactome input to a
> run is the canonical name list above. The four live per-gene sources are
> PubMed, UniProt, OpenTargets, and STRING.

### Enrich — a distinct stage after merge (`run_enrich_stage`)
The pipeline runs as four stages per gene — **fetch → extract → merge →
enrich** — not three. The non-LLM enrichment below is its own stage that
*mutates the merged record* (this is also the boundary the two-layer cache uses;
see §7):
- **STRING** 10 partners → `string_interactors`.
- **GTEx safety** → `safety_assessment`. FOXF1 flagged: high expression in
  Colon-Sigmoid, Lung, Small Intestine (max **122.1 TPM**). Logged as a WARNING.
- **CellxGene** → `cellxgene_expression` (top cell types: pericyte, endothelial,
  …; 170 cell types total).
- **OpenTargets tractability** → `tractability` (a `[0,1]` druggability score by
  strongest evidence bucket) — this is the composite's druggability term; the PubMed
  `druggability_notes` is only a weak fallback.
- **OpenTargets known drugs** → `known_drugs` (name, modality, max clinical stage) —
  display-only, listed in the report (e.g. CD276 → Enoblituzumab; FGFR4 → Erdafitinib).

Result is written to `{run}/final_annotations.json` (and appended to
`{run}/annotations.jsonl`). FOXF1's merged record: 8 functions, 8 pathways
(1 non-canonical), 9 disease associations, 9 interactors unioned with 10 STRING
partners, `confidence: 0.88`.

---

## 4a. How the GTEx and CellxGene steps actually work

Both bypass the LLM entirely — they are numeric lookups over reference data. They
play **opposite roles**: GTEx is a *penalty* (safety brake), CellxGene is a
*reward* (evidence grounding). Neither **drops** a gene; both only nudge the
final score.

### GTEx safety filter — `src/filters/gtex_safety.py`

**Data:** GTEx v8 gene-level **median TPM** table (~56k genes × 54 tissues),
downloaded once and cached at `refs/gtex_median_tpm.gct.gz`. Parsed at import
into a symbol-indexed DataFrame.

**Logic (`assess_safety`) — two-tier:**
1. Look up the gene's row. If a symbol maps to multiple Ensembl rows, collapse by
   the **max** median TPM per tissue (worst-case assessment).
2. **Tier 1 (vital organs):** if median TPM exceeds `GTEX_VITAL_TPM_THRESHOLD`
   (**> 5.0**) in **any single** vital organ — Brain-Cortex, Brain-Cerebellum,
   Heart-Left Ventricle, Liver, Kidney-Cortex, Lung, Adrenal Gland — set
   `tier1_flag = True` (hard flag).
3. **Tier 2 (secondary tissues):** if median TPM exceeds `GTEX_TPM_THRESHOLD`
   (**> 10.0**) in **≥ `GTEX_TIER2_MIN_TISSUES`** (2) of the secondary tissues —
   Small Intestine-Terminal Ileum, Colon-Sigmoid, Spleen, Skin-Sun Exposed, Whole
   Blood — set `tier2_flag = True` (soft flag).
4. `safety_flag = tier1_flag or tier2_flag`.

This is the classic **on-target / off-tumor** concern: a drug hitting a target
that's also highly expressed in healthy liver/brain/heart risks toxicity there.

**Effect on the score:** a flagged gene's composite is multiplied by a per-tier
`safety_penalty` — **×0.60** for a tier-1 vital-organ flag, **×0.80** for a
tier-2-only flag, else ×1.0 (tier 1 takes precedence). Deprioritized, *not*
eliminated (the note even warns that for a tissue-specific TF, high normal
expression may be on-target biology, so it's a "review before advancing" prompt).
Penalties are config-driven (`GTEX_TIER1_PENALTY`/`GTEX_TIER2_PENALTY`).

> **Note:** the FOXF1 example values (`×0.75`) are from the earlier single-tier run
> (flat 0.75 penalty). The mechanism is now two-tier as described above; the ranking
> logic is unchanged (flagged genes are deprioritized relative to clean ones).

### CellxGene grounding — `src/fetchers/cellxgene.py`

**Data:** CellxGene **Census** (single-cell atlas), version pinned to
`2024-07-01` for reproducibility; results cached per `(gene, tissue)` under
`refs/census_cache/`.

**Logic (`fetch_cellxgene` → `_query_census`):**
1. Slice the census to **one gene in one tissue** (default `tissue_general =
   lung`), **primary cells only** (`is_primary_data == True`, so a cell duplicated
   across datasets is never double-counted).
2. Pull the raw expression column (cells × 1), group by `cell_type`, and compute
   the **mean expression** and **cell count** per cell type.
3. Keep only cell types with **≥ 50 cells** (`census_min_cells`) so a mean isn't
   built from a handful of cells; sort by descending mean.

Its purpose is to **ground** the LLM-extracted `cellular_states` field in
*measured* per-cell-type expression rather than text claims. For FOXF1 it
returned 170 cell types in lung, top ones pericyte (4.65), endothelial (3.04),
etc. — and those measured types are appended into `cellular_states` as
`CellxGene: …` entries.

**Effect on the score:** it contributes `cellxgene_score`, a coarse **breadth**
signal based purely on *how many* cell types passed the filter
(`cell_type_count`):

```
cellxgene_score = 1.0  if ≥ 3 cell types
                  0.5  if ≥ 1 cell type
                  0.0  otherwise
```

That score enters the composite with weight **0.15** (`weight_cellxgene`). All
five genes scored 1.0 here, so in this particular run it didn't separate them —
but it rewards targets whose expression is actually measurable in single-cell
data over those that aren't.

### Side-by-side

| | GTEx safety | CellxGene grounding |
|---|---|---|
| Source | GTEx v8 median-TPM bulk table | CellxGene Census single-cell atlas |
| Question | "Is it expressed in *sensitive normal* tissue?" | "In how many cell types is it *measurably* expressed?" |
| Threshold | tier-1: > 5 TPM in **any** vital organ; tier-2: > 10 TPM in ≥ 2 secondary tissues | ≥ 50 cells per cell type to count |
| Direction | **Penalty** (×0.60 tier-1 / ×0.80 tier-2) | **Reward** (cellxgene_score, weight 0.15) |
| Drops genes? | No — deprioritizes | No — adds evidence + score |
| FOXF1 result | flagged, max 122.1 TPM lung → ×0.75 *(earlier flat penalty; see intro)* | 170 cell types → score 1.0 |

---

## 5. Network — build the graph

`src/network.py` builds a `MultiDiGraph` over the 5 genes (+ STRING satellite
nodes):

- **Nodes:** one per gene, carrying all merged attributes.
- **Edges:**
  - `pathway_comembership` between genes sharing ≥1 Reactome/literature pathway.
  - `go_bp_comembership` between genes sharing ≥1 UniProt GO-BP term (split out of
    the pathway edge; **score-neutral** since centrality uses the collapsed graph).
  - `direct_interaction` for named interactors that are also nodes.
  - `string_interaction` to STRING partners (weighted by combined score/1000).

Centrality (betweenness, degree) is computed on the **undirected projection**
`nx.Graph(G)` so edge direction/multiplicity don't distort it. Saved to
`{run}/target_network.gpickle`.

---

## 6. Score & rank — the composite

For every gene (`compute_priority_scores`):

```
disease_score = Σ  { strong:1.0, moderate:0.5, weak:0.2 }
                   over disease_associations whose name matches a disease term

composite = ( 0.25·betweenness
            + 0.15·degree
            + 0.35·min(disease_score, 1.0)
            + 0.10·druggability_score      (OpenTargets tractability [0,1];
                                            fallback 0.2 if any druggability_notes)
            + 0.15·cellxgene_score )       (1.0 ≥3 cell types, 0.5 ≥1, else 0)
            × confidence
            × safety_penalty               (0.60 tier-1 flag, 0.80 tier-2, else 1.0)
```

### Worked example — a rhabdomyosarcoma run (real, current signals)

`FGFR4, GPC3, CD276, MYOD1, SIX1` with `DISEASE_CONTEXT=rhabdomyosarcoma`
(`claude-sonnet-4-6`); NON-CANONICAL: **0/37 (0.0%)**.

| rank | gene | composite | tractability (top bucket) | known drugs | disease | safety × |
|---|---|---:|---|:---:|:---:|:---:|
| 1 | MYOD1 | 0.616 | 0.30 (PROTAC) | 0 | 4.5 | ×1.00 |
| 2 | SIX1  | 0.510 | 0.30 (PROTAC) | 0 | 1.0 | ×1.00 |
| 3 | FGFR4 | 0.452 | 1.00 (Approved Drug) | 17 (Erdafitinib…) | 2.5 | ×0.60 |
| 4 | GPC3  | 0.374 | 0.90 (antibody) | 1 (Codrituzumab) | 2.0 | ×0.60 |
| 5 | CD276 | 0.366 | 0.90 (antibody) | 2 (Enoblituzumab…) | 2.0 | ×0.60 |

**Druggability isn't destiny.** MYOD1, the master myogenic TF — classically
"undruggable" (tractability 0.30, zero drugs, PROTAC-only) — tops the ranking on
disease relevance (raw `disease_score` 4.5, capped to 1.0) and a clean GTEx profile,
while the *most*-druggable target FGFR4 (tractability 1.0, approved inhibitors) ranks
third after its ×0.60 vital-organ safety penalty. The tractability score also encodes
**modality** (small-molecule FGFR4 vs antibody CD276/GPC3 vs PROTAC-only TFs) — signal
the old binary literature bonus could not capture.

| Target network | Five-tier pathway heatmap |
|---|---|
| ![Target network](images/target_network.png) | ![Pathway heatmap](images/pathway_heatmap.png) |

The purple edge is a `go_bp_comembership` (MYOD1–SIX1, shared GO-BP transcription terms);
STRING is omitted here and lives in the Cytoscape export. The heatmap's left block holds
the network-feeding tiers, the right block (behind the divider) is audit-only. The run
also writes the self-contained `<run>/bioannot_report.html` (five tabs incl. the
five-tier Pathway Matrix and three per-gene drug-info sections; see the "Report &
post-processing" section above).

The safety penalty is what reorders the ranking here: FGFR4/GPC3/CD276 are each
flagged (×0.60) for high normal-tissue expression, so despite FGFR4's strong
druggability and centrality it can't out-rank the two clean, disease-central
transcription factors. `disease_score` is capped at 1.0 in the composite (reported
uncapped in the TSV), so being "even more disease-associated" past 1.0 adds nothing.

---

## 7. Cross-cutting machinery (not visible in the per-gene trace)

The stage-by-stage story above omits machinery that wraps every run:

### Two-layer resume cache
Re-running is cheap because results are cached at **two** independent layers
(keyed by content fingerprints, so the right thing invalidates the right layer):

- **Layer 1 — raw extraction cache** (`outputs/cache/raw/{gene}_{extract_key}.json`):
  the unfiltered per-source LLM extractions. `extract_key` hashes the fetched
  inputs + extractor model/prompt — but **excludes** the synonym map, Reactome
  reference, and confidence threshold.
- **Layer 2 — final enriched cache** (`outputs/cache/final/{gene}_{full_key}.json`):
  the merged + enriched record. `full_key` = `extract_key` **plus** the
  synonym-map and Reactome-reference file hashes.

Consequence: editing `pathway_synonyms.json` or `reactome_pathways.txt`, or
changing `CONFIDENCE_THRESHOLD`, triggers a **re-merge from the raw cache with no
re-fetch and no re-extraction** (logged as "Remerged … raw-cache, no
fetch/extract"). `FORCE_RERUN` bypasses the cache entirely. After each run,
**stale cache files** from superseded keys are pruned (unless `FORCE_RERUN`).

### Synonym feedback loop
If `AUTO_UPDATE_SYNONYMS=true`, after the run `scripts/build_synonyms.py` mines
this run's `NON-CANONICAL:` names and appends validated informal→canonical
mappings to `refs/pathway_synonyms.json`, so the **next** run's fuzzy
canonicalization (tier 2) recognizes them. Pruning runs *before* this rewrite so
the just-written final files aren't deleted as stale.

### Run report — token + cost accounting
At the end, `print_report()` summarizes gene outcomes (processed / failed /
cached / remerged / pruned), pathway quality, and LLM usage: input/output tokens,
**prompt-cache hit rate**, and an **estimated USD cost** (input, output, cache-read
@ $0.30/M, cache-write @ $3.75/M). This is the cost-estimation gate the project
rules call for before scaling to a batch run.

### Report & post-processing (auto-run at the end of each `pipeline.py` run)
`main()` runs these three **best-effort** after writing the outputs (a failure logs a
warning and the run still completes); each can also be re-run standalone against an
existing run (`outputs/latest`, or `RUN_DIR`), with **no** pipeline rerun:
- **Visualization** — `visualize_network.py` writes the run's `plots/`: the target
  network (edges by type — `pathway_comembership`, `go_bp_comembership`,
  `direct_interaction`; STRING omitted here), the per-gene score breakdown, the
  **five-tier provenance** pathway heatmap, and CellxGene expression.
- **Cytoscape export** — `scripts/export_cytoscape.py` emits
  `target_network_cytoscape.{json,cx2}` (full + targets-only), retaining **all** edge
  types including STRING (this is where STRING is explored).
- **HTML report** — `scripts/generate_report.py` builds the self-contained
  `<run>/bioannot_report.html` (offline except a D3 CDN load), with five tabs: Genes,
  Priority Ranking, an interactive D3 Network Graph, base64-embedded Plots, and a
  **Pathway Matrix** colored by the five provenance tiers (solid-swatch legend, sticky
  header, `supporting_evidence` tooltips, `DISEASE_CONTEXT`-aware labels). Each gene
  panel carries **three distinct drug-info sections** — PubMed literature notes,
  OpenTargets tractability (scored), and OpenTargets known drugs (name / modality /
  clinical stage).

### Browser launcher — `webapp/`
An alternative front door for people who do not use a terminal. It is **not** a second
implementation of the pipeline: it renders a form from `PipelineConfig` (via
`webapp/schema.py`), writes the run's gene list, and spawns `python -u pipeline.py`
with a per-run environment (`RUN_DIR`, `GENE_LIST`, plus whichever settings were
changed) — the same subprocess-with-env pattern `main()` already uses for
`visualize_network.py`. It follows the child's `PROGRESS` log lines to drive a
per-gene progress view, then serves `<run>/bioannot_report.html` and the artifacts
back. Because it drives the real entry point, a launcher run and a CLI run are the
same run. Started with `./start_bioannot.sh`; see the README's *Browser interface*
section.

### Batch variant — `batch_pipeline.py`
For ≥ 50 genes: fetches all sources synchronously, submits one **Anthropic Batch
API** job (~50% cheaper), polls until it ends, then takes the **single-source**
result per gene (no multi-source merge — the merge pass only validates pathway
names), and builds the network/TSV exactly as the standard pipeline.

---

## Flow-of-information diagram

```
 inputs/target_genes.txt   [FOXF1 TP53 EGFR KRAS]
            │
            ▼   load_gene_list()  → uppercase, ≤3 concurrent
 ┌──────────────────────── per gene (e.g. FOXF1) ──────────────────────────┐
 │                                                                         │
 │   1. FETCH (parallel API calls)                                         │
 │   ┌─────────┬──────────┬────────────┬─────────┐                         │
 │   │ PubMed  │ UniProt  │ OpenTargets│ STRING  │   + GTEx  + CellxGene   │
 │   │ 20 PMIDs│ Q12946   │ ENSG…03241 │ 10 ptnrs│   (non-LLM enrichment)  │
 │   │ abstrac.│ 32 GO    │ 2 pw/10 dis│         │                         │
 │   └────┬────┴────┬─────┴─────┬──────┴────┬────┘                         │
 │        │         │           │           │                              │
 │        ▼ validate_pmids()    │           │                              │
 │   2. EXTRACT  (claude-opus-4-8, temp=0, forced annotate_target tool)    │
 │        │         │           │           │                              │
 │     conf 0.88  conf 0.55   conf 0.55     │ ← LLM self-rates per rubric  │
 │        │         │           │           │                              │
 │        ▼─────────▼───────────▼           │   {run}/raw/FOXF1_raw.json   │
 │   3. FILTER  (keep conf ≥ 0.65)          │                              │
 │     KEEP ✓    DROP ✗      DROP ✗         │                              │
 │        │                                 │                              │
 │        ▼                                 │                              │
 │   4. MERGE  (claude-sonnet-4-6, temp=0) ◄─── STRING / GTEx / CellxGene  │
 │     source_count=1 · pathway canonicity check (NON-CANONICAL: …)        │
 │        │                                                                │
 │        ▼   {run}/final_annotations.json                                 │
 └────────┼────────────────────────────────────────────────────────────────┘
          │  (all genes merged)
                ▼
   5. NETWORK   build MultiDiGraph: pathway_comembership / go_bp_comembership /
                direct_interaction / string_interaction → target_network.gpickle
          │
                ▼
   6. SCORE     composite = (0.25·btwn + 0.15·deg + 0.35·disease
                + 0.10·drug + 0.15·cellx) × confidence × safety_penalty
          │
                ▼
   {run}/prioritized_targets.tsv   ({run} = outputs/runs/{timestamp}/, aka outputs/latest/)
   ┌─────────────────────────────────────┐
   │ 1 TP53  0.466   (×0.75 safety)      │
   │ 2 EGFR  0.459   (×0.75 safety)      │
   │ 3 KRAS  0.428   (×0.75 safety)      │
   │ 4 FOXF1 0.380   (low degree, 1 src) │
   └─────────────────────────────────────┘
```

_(This diagram summarizes the earlier FOXF1 run — hence the flat `×0.75` penalty;
current runs use two-tier `×0.60`/`×0.80`. See the intro banner and the
rhabdomyosarcoma example in §6 for current output.)_

---

## One-line summary per stage

| Stage | Input | Output | Key filter / rule |
|---|---|---|---|
| Fetch | gene symbol | PMIDs, UniProt JSON, OT associations, STRING partners | PMID regex `^\d{7,8}$` |
| Extract | source text | structured record + **LLM-rated confidence** | force tool, ~3000-word cap |
| Filter | 3 records | high-conf subset | `confidence ≥ 0.65` |
| Merge | surviving records | one merged record | ≥2 sources or conf ≥0.85; 5-tier pathway provenance (ID-matched) |
| Enrich | merged record | + STRING / GTEx / CellxGene / tractability / known-drugs | non-LLM lookups; mutates record |
| Network | all merged records | graph | centrality on undirected projection |
| Score | graph | ranked TSV | disease_score capped at 1.0; safety ×0.60/×0.80 |
| *(wrap)* | a run | cache + report | two-layer cache, stale-prune, token/cost report |
```

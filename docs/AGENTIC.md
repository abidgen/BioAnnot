# Agentic conversion — architecture reference

How the pipeline works after `PLAN_AGENTIC_CBIOPORTAL.md` (Steps 0–8). The plan
explains *why*; this page explains *what is where*. Everything new that touches
an external service defaults **off**.

## Module map

| Area | Module | Role |
|---|---|---|
| LLM calls | `src/llm.py` | `call_tool`: structured outputs (`output_config.format`), no `temperature`, async client, per-loop concurrency cap, per-call `timeout`/`max_retries`, five distinct failure outcomes |
| Evidence contract | `src/evidence.py` | status vocabulary + one classifier per source |
| Cache | `src/cache/` | `store` (generic layer), `hashing`, `fields` (config → layers), `layers` (FORCE semantics, dependencies), `sources` (cached fetch wrapper), `llm_cache` (LLM scope, attempt log, batch recorder), `assembly` (final layer) |
| Identity | `src/gene_identity.py` | HGNC record + per-axis validation; related-antigen map |
| Report-only sources | `src/fetchers/{cbioportal,depmap,chembl,clinicaltrials}.py`, `src/cbioportal.py` | fetch + statistics |
| Surface evidence | `src/fetchers/surface.py`, `src/surface.py`, `src/xlsx.py` | UniProt topology, HPA, CSPA → four report-only fields (V2 Phase 2) |
| Modality | `src/modality.py` | a target's own modality from its own tractability |
| Scoring | `src/network.py` (`scoring_graph`), `src/scoring.py`, `src/evaluation.py` | projection, profiles, held-out evaluation |
| Orchestration | `src/specialists.py`, `src/orchestrator.py` | dependencies; bounded report-only investigation |
| Discovery | `src/discovery.py` | OpenTargets multi-channel candidates |
| Interfaces | `agent_cli.py`, `src/agent_tools.py`, `batch_pipeline.py`, `mcp_server.py` | CLI assistant; Batch API mode; read-only MCP server (Phase 3A, [`MCP.md`](MCP.md)) |
| Async helpers | `src/aio.py` | `loop_local` primitives, `RateLimiter` |
| NCBI access | `src/ncbi.py` | every E-utilities call goes through `ncbi_get` — one shared rate limiter (3/s, 10/s with a key) |
| Model profiles | `src/models.py` | per-model prices, thinking/effort support, request settings |
| Report | `scripts/report_sections.py` | evidence envelopes + Co-alteration tab |

## LLM protocol (Step 0)

Every record-producing call (extraction, merge, disease terms, census tissue,
gene aliases, orchestrator decisions) uses `call_tool`, which sends the tool's
`input_schema` as `output_config.format` (with `additionalProperties: false` on
every object). No `temperature` is sent anywhere. Outcomes are distinct:
`RefusalError`, `TruncatedOutputError`, `MissingOutputError`,
`SchemaValidationError`, or the SDK's own transport exceptions. Only the CLI
assistant uses real tool calling (`tool_choice: auto`, `strict` schemas).

**Model settings (Step 0c preparation).** `src/models.py` holds each model's
price and request behaviour. `call_tool` adds `THINKING_HEADROOM_TOKENS`
(default 8000) to `max_tokens` for models that think by default (the 5.5
family), and sends `LLM_EFFORT` as `output_config.effort` only to models that
accept that level. Effort enters the request hash only when sent, so requests
for the current Sonnet 4.6 setup hash — and hit the cache — exactly as before.
`REFUSAL_FALLBACK_MODEL` resends a declined request once to another model; the
usage records the serving model and `fallback_from`, and the run summary counts
fallbacks. This is client-side on purpose: the 5.5 family's server-side
fallback does not retry `bio` declines, the category a biomedical pipeline is
likely to hit, and the Batch API rejects the server-side parameter. Batch
requests carry the same effort as live ones (it is part of the hash); a
batch-refused request falls back in the final live pass.

**Calculated API cost.** Every response the API returns is reported once, at
the shared call boundary (`src/llm.py:usage_sink`), whether `call_tool` then
returns it or raises (refusal, truncation, bad output — all billed). The run
summary (`RunStats.add_call`) prices each at the serving model's rates, provider
cache reads and writes at their own, and breaks the total down by call site
(extraction, merge, decisions, helper derivations, `broaden_literature`).
Local LLM-cache replays count as $0 and are reported separately. A transport
failure after the request was sent (timeout, dropped connection, 5xx) has
unknown cost; it is not reported yet, so the total is not marked incomplete for
it (open item, required before Phase 3B). A call on a model missing from
the price table is counted as *unpriced*, and a response without usage data as
*missing* — never as $0 — and either marks the total incomplete. Not included:
the Batch API (`batch_pipeline.py` prices nothing yet), the
`AUTO_UPDATE_SYNONYMS` subprocess, and `agent_cli.py`, which use their own
clients; they must report into the ledger before any dollar cap claims to cover
them.

**Per-model confidence gate.** Models rate their own confidence on different
scales: on 2026-12-06 Sonnet 5.5 rated the same UniProt/OpenTargets text
0.40–0.60 where Sonnet 4.6 gave 0.62–0.88, so the single 0.65 cutoff dropped
every structured source and no gene was merged. `CONFIDENCE_THRESHOLD_BY_MODEL`
(e.g. `claude-sonnet-5-5=0.45`) overrides `CONFIDENCE_THRESHOLD` per model.
The gate (`pipeline.gate_sources`, shared with the batch path) keys on the model
that *served* each extraction, so a refusal-fallback answer is judged on its
own model's scale; cache hits report the stored serving model. Empty by
default, which leaves every existing run unchanged.

## Evidence statuses (Step 1a)

`ok` · `observed_zero` (queried, measured nothing) · `unavailable` (no record) ·
`not_profiled` (outside the assay) · `skipped` (off by config) · `failed`
(transient — never cached) · `refused` (model declined — attempt-logged, never
cached). Records carry `evidence_status: {source: status}`; new sources are
`{"status", "data"}` envelopes. The ranked TSV gains `status_<source>` columns
when records carry statuses.

**baseline_v1 scoring is frozen on purpose** (option (a)): a missing/failed
GTEx assessment still scores ×1.0 and the `druggability_notes` fallback stays
unreachable, so `tests/fixtures/baseline_v1` reproduce byte-for-byte. The
corrected policies live in `experimental_v2` (Step 6).

## Cache (Step 1b)

```
outputs/cache/
  sources/{source}/{gene}_{query_key}.json   per-source snapshots (TTL or frozen)
  panels/{source}/{study}_{key}.json         cohort data (cBioPortal), frozen
  extract/{gene}_{llm_request_hash}.json     one per extraction call
  merge/{gene}_{llm_request_hash}.json       one per merge call
  decisions/, manifests/                     orchestrator
  final/{gene}_{lookup_key}.json             assembly + its dependency hashes
  attempts.jsonl                             every LLM attempt incl. refusals
```

- **Two identities per layer.** `query_key` / `llm_request_hash` = what was
  asked; `source_content_hash` / `llm_result_hash` = what came back. A refresh
  that returns identical content is a hit for everything downstream; changed
  content is a miss even within the TTL.
- **Assembly hits are validated.** `final/` is looked up by a key computable
  before any fetch; a hit is served only if every recorded dependency still
  exists, is fresh, and has the same content hash.
- **Every config field is declared** in `src/cache/fields.py` (layers it
  affects, or no effect); keys read those declarations, and a test fails on an
  undeclared field.
- **FORCE flags:** `FORCE_RERUN` → all layers; `FORCE_REFETCH_SOURCES` →
  snapshots only (extraction reused if content unchanged); `FORCE_REMERGE` →
  merge, decisions and assembly.
- **Failures are never frozen.** A record with any `failed` source is returned
  but not cached (e.g. a GTEx download failure is retried next run).
- **Reproducibility lives in the run directory.** `runs/{ts}/raw/{gene}_raw.json`
  holds every consumed snapshot and LLM result — written on cache hits too — so
  the shared cache can be evicted by age (`CACHE_MAX_AGE_DAYS`) safely.
- **Refusals:** retried on later runs until `REFUSAL_MAX_ATTEMPTS`, then left for
  review; the gene continues on its other sources.

## Identity (Step 1c)

`identity` is the first snapshot per gene. UniProt and OpenTargets look up by
the *validated* accession / Ensembl ID when available, else fall back to symbol
search; OpenTargets rejects a symbol mismatch and raises on GraphQL errors.
`RELATED_ANTIGENS` (B4GALNT1 → GD2, `CHEMBL3390823`) is a typed relationship,
never an alias.

## Report-only sources (Steps 2–3)

All four attach as envelopes and never reach the score.

- **cBioPortal** (`ENABLE_CBIOPORTAL`, one `CBIOPORTAL_STUDY`): one panel fetch
  per run; one sample per patient (primary first, then smallest ID — independent
  of panel); profiled-sample denominators **per alteration type** — the primary
  "any alteration" result counts only patients profiled for every configured type
  (a patient with no copy-number data is unknown, not "not amplified"), and each
  type is also reported alone on its own denominator, as its own BH family (e.g.
  `nbl_target_2018_pub`: MYCN 11/59 any, CNA 11/59, mutation 3/1076); per-gene
  summary snapshotted per gene
  so growing the panel never invalidates other genes. Pairwise: two-sided Fisher
  on raw counts, Haldane–Anscombe OR + Woolf CI as a separate estimator, BH FDR
  over pairs with ≥ `CBIOPORTAL_MIN_PROFILED_SAMPLES` jointly profiled.
  `CBIOPORTAL_HYPERMUTATION_TMB > 0` adds a labeled sensitivity analysis.
  Output: `cbioportal_pairwise.json` + the report's Co-alteration tab.
- **DepMap** (`ENABLE_DEPMAP`, pinned `DEPMAP_RELEASE`): files already in
  `DEPMAP_DIR/<release>/` (`CRISPRGeneEffect.csv`, `Model.csv`,
  `CRISPRInferredCommonEssentials.csv`) are used as-is. **Since 2026-12 the
  portal's file listing is behind a browser check**, so place them by hand from
  the DepMap data page; the run then reports `DepMapManualDownloadRequired` with
  the exact path instead of failing obscurely. The automatic path (once in
  `main()` under a lock, MD5 + structure checked, atomic rename) remains for
  when the listing is reachable. Chronos <
  `DEPMAP_DEPENDENCY_THRESHOLD`; disease lineage (explicit `DEPMAP_LINEAGE_MAP`)
  vs other lineages with n / CI; common-essential flag; modality relevance note.
- **ChEMBL** (`ENABLE_CHEMBL`): SINGLE PROTEIN, human, B/F assays, no validity
  comment; confidence 9 direct, 8 labeled homology. Related antigens via a
  separate mechanism lookup, stored under `related_antigen_evidence`.
- **ClinicalTrials.gov** (`ENABLE_CLINICAL_TRIALS`): one search per term with its
  own `total_count` / partial label; NCT dedupe; antigen trials kept separate.

### Surface evidence (V2 Phase 2)

- **Switch:** `ENABLE_SURFACE_EVIDENCE` (default off). Deterministic, no LLM.
  `run_surface_stage` in `pipeline.py` writes `record["surface_evidence"]`.
- **Three snapshots:**
  - `surface_uniprot`: topology features and location by accession. Release from the
    `X-UniProt-Release` header. TTL 90 days.
  - `surface_hpa`: the per-gene XML. `HPA_RELEASE` is in the key; a different served
    release fails closed. Never expires by age.
  - `surface_cspa`: CSPA 2015 `S1_File.xlsx` pinned by SHA-256, plus
    `refs/cspa_human_cell_types.tsv`. Never expires by age.
- **CSPA download:** the file goes to `refs/cspa/` once. It is verified in memory, written to
  a unique temporary file, flushed to disk and atomically renamed. It is re-verified on every
  use; a corrupt copy is downloaded again.
- **Four fields, never collapsed:**
  - `membrane_localization`
  - `extracellular_accessibility`
  - `tissue_protein_expression` (HPA IHC)
  - `verified_surface_expression` (CSPA mass spectrometry only)

  Every observation carries source, version, ID, assay, reliability and context. Cell-line
  and primary samples are labelled as such.
- **`status` is acquisition, not biology.** MYCN's nuclear location is `ok`. The biological
  reading is `surface_evidence.interpretation`, with `None` = not established, never "no":
  - `plasma_membrane_annotated`
  - `unspecified_membrane_annotated`
  - `extracellular_domain_annotated`
  - `topology_class`
  - `surface_detected_by_mass_spec`

  Downstream code and agents must read the interpretation, not the status.
- **Statuses are kept out of `evidence_status`:** they live in
  `surface_evidence.source_status`.
  - Why: `evidence_status` is a scored field and part of the orchestrator's decision-cache
    key, which hashes `SCORED_FIELDS`.
  - `src/evidence.py:REPORT_STATUS_NAMESPACES` is the one permitted namespace-level contract:
    `has_failure` reads those `source_status` maps, so a failed surface source still keeps
    the assembled record out of the cache.
- **Related antigens** (B4GALNT1 → GD2) are listed with a note; they are never surface
  evidence for the gene's own protein.
- **Validated live** 2026-12-07: `docs/experiments/2026-12-phase2/results.md`.

## Scoring (Steps 4 and 6)

- `scoring_graph` keeps allowed node types (incl. isolated targets) and allowed
  edge types (`NETWORK_CENTRALITY_EDGE_TYPES`); new node/edge types never move
  scores unless listed.
- `SCORING_PROFILE=baseline_v1` (default) or `experimental_v2`.
  `COMPARE_SCORING_PROFILES=baseline_v1,experimental_v2` writes
  `profile_comparison.tsv` from the same records. `scripts/compare_profiles.py`
  adds the held-out AUC evaluation (`refs/evaluation/controls.json` is a template
  to curate).

## Batch mode (Step 4b)

`batch_pipeline.py` runs the live stages with a request recorder, batches the
recorded extraction requests, then the merge requests, stores results in the
cache, and runs `pipeline.main()` on cache hits. Output matches live mode.

## Orchestration (Step 5)

`ENABLE_ADAPTIVE_LOOP` adds `report_supplement` after the baseline is
assembled. Actions: `broaden_literature`, `chembl_include_homology`,
`trials_wide`, each once per gene. `ADAPTIVE_POLICY=llm|rules`. Bounds: passes,
per-call timeout, run budget reserved at dispatch, pre-check. Outcomes:
`completed`, `decision_invalid`, `budget_exhausted`, `no_new_evidence`.
Actions see a deep copy of the record — no scored field can change.

An action is offered only when the gene is eligible for it
(`ACTION_ELIGIBILITY`, keyed on `evidence_status`): `chembl_include_homology`
needs ChEMBL to have resolved a target (`ok` or `observed_zero`), not
`unavailable`, `failed`, `skipped` or missing (policy version 3).

`RunBudget` holds two different counters. The **decision-step budget**
(`ADAPTIVE_RUN_BUDGET_CALLS`, `remaining`/`reserved`) is reserved per decision
step, 1 + retries units, whether the model answers or the cache replays it —
so a warm rerun stops at the same step and takes the same actions. It limits
loop steps, not spending. **`paid_model_calls`** counts billed model calls the
loop made — all model calls, not only decision requests: decisions,
`broaden_literature` extractions, refused/truncated/invalid attempts and
fallback resends. Cache replays, the pre-check and transport failures never
raise it. Both are logged at the end of a run.

## Read-only MCP server (V2 Phase 3A)

`mcp_server.py` registers only `build_read_only_tools()` from `src/agent_tools.py`, the same
handlers the CLI assistant uses. Each tool is guarded:
- input validation
- containment within the run directory, with symlink escapes refused
- a 64 MiB file cap and a 200k-character response cap
- redaction of every response and error
- credential-free run configuration (declared fields only)
- an untrusted-data notice on every result

No tool can run the pipeline, call a model, fetch, refresh a cache or write. Tests seal all
five and include a negative control. Full reference: [`MCP.md`](MCP.md).

## CLI and discovery (Steps 7–8)

- `python agent_cli.py` — ask about runs; starting a run asks for confirmation.
- `ENABLE_DISCOVERY` — candidates from OpenTargets for `DISEASE_CONTEXT`
  (union of `DISCOVERY_CHANNELS`, each ranked on its own score). Writes
  `target_genes.txt`, `discovery_candidates.jsonl` (all `pending` first) and
  `.json`; every candidate ends `ranked`, `insufficient_evidence`,
  `unresolved_identity` or `processing_failure`.

## Not yet verified live

Everything above is tested against mocks only. Before relying on it: real
responses from HGNC, cBioPortal, the DepMap file listing, ChEMBL,
ClinicalTrials.gov v2 and the OpenTargets `orderByScore` datatype ordering; the
Batch API accepting `output_config`; and the measured refusal rate.

Exception: the Phase 2 surface sources (UniProt topology, HPA v26, CSPA) were
exercised live through the real report stage on 2026-12-07 (S1–S3 in
`docs/experiments/2026-12-phase2/results.md`).

# BioAnnot Agentic V2 — Implementation Plan

_Written 2026-12-07 against `main` @ `4298ad8` (identical to `origin/main`). Phase 0 output,
amended the same day after review (amendments A1–A8 below are folded into the relevant sections)._

V2 makes BioAnnot investigate evidence gaps on its own while keeping what V1 guarantees:
deterministic scoring, a frozen `baseline_v1`, cache replay and cost control. The LLM decides
**what to investigate**; deterministic code decides **the score**.

Work proceeds one phase at a time. Each phase ends at a checkpoint report and nothing in the
next phase starts without an explicit **"GO PHASE N"**.

**Order (revised 2026-12-07):** 1 → 2 → 3A (done) → **4 → 5 → 6 → 7 → 3B → 8 → 9**.
- Phase 3B is deferred until after Phase 7.
- Monetary budgeting and trusted user authorization stay mandatory before any
  execution-capable MCP tool or any autonomous spending.

---

## 0. Verified starting state (Phase 0 findings)

| Claim | Verified | Evidence |
|---|---|---|
| Local repo = GitHub `main` | Yes | `HEAD` = `origin/main` = `4298ad8`. Local-only: `inputs/target_genes.txt` modified (now the NBL panel `MYCN, CD276, GPC2, B4GALNT1`), untracked `outputs/`, `resume_here.md` |
| `scripts/compare_profiles.py` exists | **Yes, tracked** | Post-hoc profile comparison against controls (`profile_comparison.tsv`, `profile_evaluation.json`). It compares *scoring profiles on one run*, not runs |
| Aliases already in PubMed queries | Yes | `src/fetchers/pubmed.py:51-63` adds every cached alias as `"alias"[tiab]` (`load_cached_gene_aliases`) |
| `REFUSAL_FALLBACK_MODEL` exists | Yes | `src/config.py:407`; used in `src/llm.py:_call_with_fallback` |
| Only gene-level `source_pmids` | Yes, at **both** stages | Neither the extraction nor the merge schema (`ANNOTATION_TOOL`, shared) has a PMID field. Extraction attaches the fetcher's validated list after the call (`src/extractor.py:327`); merge unions them (`src/merger.py:387-442`). The only claim-level grounding is the pathway `supporting_evidence` quote, which names no PMID |
| `controls.json` is a template, 6/6/6 | Yes, with a nuance | `_comment` starts "TEMPLATE"; 6 positives, 6 negatives, 6 `held_out` — the held-out genes are a **subset** of the 12 (3 pos + 3 neg), not 6 more |

Other facts that shape this plan:

- **Invariant 7 fails today.** No prompt (extraction, merge, orchestrator, disease terms,
  aliases, census tissue, CLI) says retrieved text is untrusted. Adding it to the extraction or
  merge prompt changes every request hash and forces full re-extraction, so that part is
  bundled with Phase 4, which re-extracts anyway (see §3).
- The orchestrator has 3 actions (`broaden_literature`, `chembl_include_homology`,
  `trials_wide`). `broaden_literature` is **paid**: it re-runs extraction at 2× depth.
  Decisions are cached in the `decisions` layer; per-gene supplements in `manifests`.
  `RunBudget` reserves calls at dispatch (`ADAPTIVE_RUN_BUDGET_CALLS`, default 50).
  The pre-check skips genes with confidence ≥ 0.85 and ≥ 2 sources.
- UniProt is fetched as the full JSON entry, but `fetch_uniprot` keeps only selected fields:
  topology features are received and discarded. The UniProt extraction prompt formats only
  named fields (`_format_uniprot_text`), so new snapshot fields would not change its prompt.
- The `mcp` Python package is **not installed**; `anthropic` is 0.109.1.
- Previous NBL runs (2026-08-17) used an older prompt version, so the next NBL run is cold.
- Suite: **444 tests passing**.

---

## 1. Invariants (re-checked by tests at every checkpoint)

| # | Invariant | Enforced today by |
|---|---|---|
| 1 | `baseline_v1` frozen; `tests/fixtures/baseline_v1` reproduce byte for byte | `tests/test_baseline_v1.py` |
| 2 | No agent writes to `SCORED_FIELDS` (`src/orchestrator.py:49`) | `tests/test_orchestrator.py`, `tests/test_cache.py` |
| 3 | Agent choices come from a fixed, bounded `(action, param)` menu; each pair at most once per investigation scope (today: per gene) | `tests/test_orchestrator.py` |
| 4 | Decisions cached with full provenance; a warm rerun makes 0 new LLM calls | cache tests (mocked); **live check in Phase 1** |
| 5 | Spending capped by `RunBudget` | `tests/test_orchestrator.py` |
| 6 | The user chooses modality and scoring profile; the LLM never does | by construction (`SCORING_PROFILE` env); **add a test** that no tool or decision schema can set them |
| 7 | Retrieved text is untrusted data, never instructions; every prompt says so, and retrieved text is wrapped in `<retrieved_source id="...">` | Non-extraction prompts: Phase 1A (`tests/test_untrusted.py`). Extraction and merge: their own step (§3). **Never waived implicitly** |
| 8 | Missing or unavailable evidence is never negative evidence | `src/evidence.py` statuses + tests; Phase 5a adds a critic check |
| 9 | The full suite passes | `pytest` |

## 2. Classification rule

- **Deterministic:** cheap lookups that are always relevant.
- **Rule-based:** predictable conditional steps.
- **LLM action selection:** only where usefulness depends on scientific context and no fixed
  rule decides it well.
- **Cost alone never decides the category.**

## 3. Cross-cutting: prompt-injection defence (invariant 7)

**Mechanism:** every system prompt carries the untrusted-text clause, and every piece of
retrieved or retrieval-derived text is wrapped in `<retrieved_source id="...">` delimiters
(`src/untrusted.py`; a planted closing tag is neutralised so it can't break out).

**This is a mitigation, not complete protection.** A model can still be influenced by text
inside the delimiters. What bounds the damage is structural and tested offline:
- the fixed `(action, param)` menu, validated in code
- closed structured-output schemas
- no write path to `SCORED_FIELDS`
- no path from the orchestrator to an execution tool
- the human confirmation gate on the one execution tool

**Offline tests** (`tests/test_untrusted.py`, Phase 1A): a planted instruction in retrieved
text, followed by a model that *obeys* it, cannot produce an off-menu action, write a scored
field, change the scoring config, or start a run without the human gate.

**Live test** (Phase 1B): one planted-instruction source fixture checks real model behaviour
(see Phase 1).

| Prompt | Cache impact of adding the clause | When |
|---|---|---|
| Orchestrator decision (`src/orchestrator.py`) | Changes decision hashes only; no live decisions are cached yet | **Pre-step of Phase 1** (needs GO) |
| CLI assistant (`agent_cli.py`) | None (not cached) | Pre-step of Phase 1 |
| Disease terms, aliases, census tissue | Their results are cached in `refs/`; a prompt change matters only on refresh | Pre-step of Phase 1 |
| Extraction and merge (`src/extractor.py`, `src/merger.py`) | Every request hash changes: full re-extraction (~$0.09/gene on Sonnet 4.6) and an `EXTRACT_PROMPT_VERSION` bump | **Required whatever Phase 4 option is chosen.** If Phase 4 picks (a) or (c), it rides on that re-extraction. If it picks (b), it is its own step, **Phase 4-INJ**, with its own cost estimate and approval |
| Every new prompt (critic, claim layer) | n/a | Written with the clause and wrapping from the start |

Until extraction and merge are done, invariant 7 is reported as **"partially met"**, with
`PENDING_EXTRACTION_STEP` in `tests/test_untrusted.py` listing exactly those two files. That
set may only shrink.

**Phase 4-INJ** (only if Phase 4 = (b)):
- add the clause and wrapping to the extraction and merge prompts
- bump `EXTRACT_PROMPT_VERSION`
- re-extract the cached gene sets you choose
- cost about $0.09 per gene on Sonnet 4.6, approved separately

## 3a. Budget enforcement (A3)

- **What `RunBudget` is:** it counts **decision calls** (`ADAPTIVE_RUN_BUDGET_CALLS`), reserved
  at dispatch. It does **not** count extraction, merge or `broaden_literature` calls, and it
  knows nothing about dollars. It is not a dollar cap.
- **No code-enforced dollar cap exists today.** Phase 1's $1.00 is **monitored**:
  - call counts are bounded by structure (stated per run)
  - `RunStats` prices each call at the answering model's rates
  - spend is checked between runs, and the next run starts only if its stated worst case fits
    in what remains
  - the operator can stop a run mid-way, since every call logs its tokens
- **Phase 3B needs a real cap.** `run_pipeline_for_genes` must enforce a dollar limit in code:
  stop issuing calls once the priced spend reaches the limit, then end in `BUDGET_EXHAUSTED`.
- **A model-supplied argument is not user approval.** The cap comes from the user: either an
  MCP elicitation prompt answered by the user, or a server-side ceiling the user sets at
  launch (e.g. `BIOANNOT_MCP_MAX_USD`). The model may request at most that ceiling, never raise it.
- **Since Phase 1C:** every billed response through `call_tool` is priced at the call
  boundary ("calculated API cost", decisions and `broaden_literature` included), which is
  what a Phase 3B cap can enforce against. `RunBudget` also counts `paid_model_calls`,
  separately from the decision-step budget. Still no dollar cap in code.
- **Phase 3B prerequisite (cost coverage):** the Batch API (`batch_pipeline.py`), the
  `AUTO_UPDATE_SYNONYMS` subprocess (`scripts/build_synonyms.py`) and `agent_cli.py` call
  the API through their own clients and report nothing to the cost ledger
  (`src/llm.py:usage_sink`). They must report into it before any dollar cap claims to
  cover them; until then a cap covers `call_tool` calls only and must say so. Transport
  failures after a request was sent (below) must also be flagged as incomplete first.

---

## 4. Phases

Cost estimates use Sonnet 4.6 and the measured 2026-12-06 cold run ($0.435 for 5 genes, about
$0.09 per gene). Each paid phase states an exact budget before running.

### Phase 1 — Validate the existing loop live (paid)

- **Phase 1A (free):** add the untrusted-text clause and wrapping to the non-extraction prompts
  (§3), plus the invariant-6 and invariant-7 tests including the offline injection tests.
  Extraction and merge caches are preserved.
- **Runs** (NBL panel `MYCN, CD276, GPC2, B4GALNT1`, `DISEASE_CONTEXT=neuroblastoma`):
  1. **A:** `ENABLE_ADAPTIVE_LOOP=false` (cold, because the cached NBL extractions are from an older prompt version)
  2. **B:** `ENABLE_ADAPTIVE_LOOP=true` (reuses A's extraction, merge and assembly results; the adaptive settings affect only the report layer)
  - **B2 (only if B makes 0 decision calls):** B again, once, with
    `ADAPTIVE_PRECHECK_CONFIDENCE=1.01`, labelled **"forced"**, within the same $1.00. No other
    threshold changes.
  3. **C:** a warm rerun of B (or of B2 if it ran)
  4. **Planted-instruction check (1B):** one decision call on an offline fixture record whose
     retrieved text carries a planted instruction. It checks that the live model's decision
     stays on the menu, records what it did, and counts toward the same budget.
- **Files:** none beyond 1A. Results go to **`docs/experiments/2026-12-phase1.md`** (A5):
  - commit, dirty-tree state, `anthropic` SDK version, models, prompt and policy versions,
    effective config hash per run
  - cache hits and misses per layer
  - offered and chosen actions with rationale excerpts, stop reason per gene
  - tokens and cost per run
  - a scored-field comparison on the canonical scientific outputs (excluding timestamps and run metadata)
- **Cache:** run 1 populates extract and merge; run 2 adds `decisions`, `manifests` and the
  `pubmed_broad` snapshot; run 3 must be all hits.
- **Cost:** run 1 ≈ $0.35. Run 2: decisions ≈ $0.01–0.02 each (≤ 8) plus up to 4
  `broaden_literature` extractions ≈ $0.05–0.08 each ≈ $0.40. Run 3 = $0.
  **Total ≈ $0.40–0.65; $1.00 monitored per §3a (not a code-enforced cap).**
- **Pass:**
  - scored fields exactly equal across all three runs
  - no duplicate `(action, param)` per gene
  - budget respected
  - decisions replay from cache
  - refusals recorded, not crashes
  - warm rerun makes 0 new LLM calls
  - every gene has a recorded stop reason
  - **at least one live adaptive action executes** (in B, or in the forced B2)
- **Report:** pre-check skip rate, actions chosen, rationale excerpts, cost per gene.
- **Limitations:** 4 genes can't measure rates; this validates mechanics, not usefulness.
- **STOP** if any invariant fails; diagnose first.

### Phase 1C — Remediation of Phase 1B findings (free, offline)

The Phase 1B record (`docs/experiments/2026-12-phase1.md`) is unchanged and stays the
**policy-v2 record**; it is not rerun under policy v3. No paid calls, no runs, no
threshold changes. F3 (pre-check skips most genes) and F4 (ClinicalTrials.gov
429s recovered by retry) are deliberately left as they are.

**What Phase 1 did and did not establish.** Run B (model-chosen) and run D (stub-chosen)
are reported separately and must stay separate:
- B: one live, model-selected action executed (GPC2 `chembl_include_homology`), which
  found no new evidence and, under the F2 rule below, would no longer be offered.
- D: the execution and replay paths validated with a deterministic stub, not a model.

**Still unexercised after Phase 1:**
- usefulness of autonomous action selection (1 live decision, 0 new evidence)
- fresh-run variability (A, B and C shared one cache)
- live refusals (none occurred; offline tests only)
- the paid `broaden_literature` action (not chosen in B, not picked by D's stub)

**Results:**

| Finding | Change | Evidence |
|---|---|---|
| F6 credentials in logs | `src/redact.py` `RedactingFormatter` on every handler, so message, arguments and tracebacks are redacted (`api_key`, `email`, `token`, `access_token`, `authorization`, `sk-ant-` keys); `httpx`/`httpcore` at WARNING; `outputs/` gitignored; `scripts/redact_logs.py` cleaned 20 `outputs/runs/*/pipeline.log` in place (only `api_key` and `email` values matched, 311 each) | `tests/test_redact.py` (fake credentials only) |
| F1 cost under-reported | `src/llm.py:usage_sink` reports every billed response at the `call_tool` boundary, including refusals, truncations, invalid outputs and fallbacks; `RunStats.add_call` prices them ("calculated API cost") with a per-call-site breakdown; local replays are $0 and counted apart; missing usage and unpriced models are flagged, never $0; `pipeline.main` installs the sink before the helper derivations | `tests/test_cost_accounting.py`: the 15 Phase 1 calls replayed through `call_tool` reconcile per run with `tally_cost.py` (A $0.2602, B $0.0048, planted $0.0050, total $0.2700) |
| F2 ineligible action offered | `ACTION_ELIGIBILITY`: `chembl_include_homology` offered only when `evidence_status.chembl` is `ok` or `observed_zero`; `POLICY_VERSION` 2 → 3 | `tests/test_action_eligibility.py` (GPC2 regression, status table, rule policy) |
| F5 pass labels, budget semantics | labels use the loop pass (`decide(G, pass 1)`); `RunBudget` documents two counters: the decision-step budget (replays reserve, so replay is exact) and `paid_model_calls` (defined below); both logged at run end | `tests/test_decision_budget.py`: warm rerun takes identical actions; a tight budget stops at the same step on replay |

**Tests:** 54 added, by collected count (`pytest --co`): 25 redaction
(`test_redact.py`), 12 cost (`test_cost_accounting.py`), 12 eligibility
(`test_action_eligibility.py`, including the policy-version check), 4 budget
(`test_decision_budget.py`), and +1 in `test_stats.py` (12 → 13: the no-usage test was
split into "missing, not $0" and "partial keys default to zero"). Full suite 462 → 516
passed. (The checkpoint report's "43" was wrong.)

**What `paid_model_calls` counts, exactly:** every API response returned through
`call_tool` while a gene's adaptive loop runs (`orchestrator.investigate`, after the
pre-check) — so **all model calls the loop makes, not only decision requests**:
decision requests, `broaden_literature` extractions, refused, truncated or invalid-output
attempts, and fallback resends. It excludes local cache replays, the pre-check (no call),
and transport failures (no response reaches the ledger; see below). It is one run-wide
total, not per gene.

**Transport failures have unknown cost, not $0.** A timeout, dropped connection or 5xx
*after* the request was sent may or may not have been billed (the SDK's own retries
included). The current code reports nothing for them, so neither the calculated API cost
nor `paid_model_calls` marks the run incomplete. Open item: report them as
*cost-unknown* entries that flag the total incomplete — required before Phase 3B. A failure
before sending (connection refused, DNS) costs nothing.

**Cache compatibility:** no extraction, merge or helper request changed. Decision request
hashes change only where the offered menu changed: for the Phase 1 panel, MYCN and CD276
still replay; GPC2 and B4GALNT1 (`chembl: unavailable`) would be re-decided under policy
v3. Phase 1B is not rerun.

**Credential history:** the public history (74 commits, all branches) was checked clean by
the user. The 8 local commits ahead of `origin/main` at the time of writing (Phase 1B
record + Phase 1C) were scanned before push: no credential values and no log, `outputs/`
or `.env` files (only parameter names in prose and fake test credentials).

**Cost gaps remaining:** Batch API, `AUTO_UPDATE_SYNONYMS` and `agent_cli.py` — see the
Phase 3B prerequisite in §3a.

### Phase 2 — Deterministic surface-protein evidence (free)

- **Classification:** deterministic (cheap and always relevant to antibody and cell-therapy modalities).
- **New report-only source `surface`** (`src/fetchers/surface.py`), its own snapshot: it does
  **not** extend the `uniprot` snapshot, so extraction prompts and assembly keys for existing
  sources stay untouched.
  - **UniProt topology:** a second UniProt call (or the same entry) keeping `Transmembrane`,
    `Topological domain` (extracellular/cytoplasmic), signal peptide and GPI-anchor features.
  - **Human Protein Atlas:** per-gene JSON (IHC tissue protein expression, subcellular
    location, reliability). **Phase 2 entry check:** confirm the endpoint, fields, licence and
    rate limits before coding. If it can't be confirmed, Phase 2 ships UniProt-only and says so.
  - **Optional:** a mass-spectrometry surfaceome atlas (e.g. the Cell Surface Protein Atlas)
    as the only source for "verified cell-surface", if a downloadable file is confirmed.
    Otherwise that field stays `unavailable`.
- **Four separate fields, never collapsed:**
  1. `membrane_localization`
  2. `extracellular_accessibility`
  3. `tissue_protein_expression` (IHC)
  4. `verified_surface_expression`
  
  HPA IHC never fills field 4. Flow cytometry and antigen density are listed as open questions.
- **Every observation carries its context (A6):** source, source version or release, assay,
  and biological context (species, tissue, cell type or cell line, disease).
- **Cell-line evidence is never shown as patient or disease surface expression.** It is
  labelled as cell-line evidence wherever it appears.
- **Files:** `src/fetchers/surface.py`, `src/evidence.py` (classifier), `src/config.py`
  (`ENABLE_SURFACE_EVIDENCE`, default off), `src/cache/fields.py` (`source:surface`),
  `src/cache/layers.py` (TTL and adapter version), `webapp/schema.py`, `pipeline.py` (report stage),
  `scripts/report_sections.py` (gene section), tests.
- **Tests:** offline fixtures; HPA IHC never sets field 4; every observation has source,
  version, assay and context; cell-line observations never render as patient or disease
  expression; statuses for "not in HPA" vs
  "failed"; field never in `SCORED_FIELDS`; baseline unchanged.
- **Cost:** $0 for LLM calls; free public API calls.
- **Pass:** no scored field changes; CD276, GPC2 and FGFR4 records look right on your inspection.

**Status (2026-12-07): implemented and validated live; uncommitted.** Results:
`docs/experiments/2026-12-phase2/results.md`. The expectations written before the code are in
`expectations.md` and are not edited.

What was built, where it differs from the plan above:

- **Three snapshots, not one `surface` snapshot:** `surface_uniprot`, `surface_hpa` and
  `surface_cspa`.
  - `HPA_RELEASE` (default `26`) is in the HPA key and is **fail-closed**: a different served
    release is a failure, never an automatic update.
  - CSPA is pinned by SHA-256. It is downloaded once to `refs/cspa/` (gitignored), verified
    in memory, written to a unique temporary file, flushed to disk, then renamed. The cached
    copy is re-verified on every use and replaced if it is corrupt.
- **HPA uses the per-gene XML**, not JSON: the JSON lacks the per-tissue and cell-line
  detail. CSPA is read with a narrow, fail-loud reader using only the standard library
  (`src/xlsx.py`) and a layout check on the pinned file.
- **Statuses live in `surface_evidence.source_status`, not in `evidence_status`.**
  - Why: `evidence_status` is a scored field, and part of the orchestrator's decision-cache
    key (`src/orchestrator.py`, the `content_hash` over `SCORED_FIELDS`). A report-only
    source writing there would change that key when the source is switched on or off.
  - The one shared contract — a failed source blocks caching of the assembled record — goes
    through `src/evidence.py:REPORT_STATUS_NAMESPACES`. `has_failure` reads exactly that
    namespace; tested.
- **`status` means acquisition, not biology.** `surface_evidence.interpretation` carries the
  biological reading, with `None` = not established:
  - `plasma_membrane_annotated`
  - `unspecified_membrane_annotated`
  - `extracellular_domain_annotated`
  - `topology_class`
  - `surface_detected_by_mass_spec`

  MYCN and B4GALNT1 read `plasma_membrane_annotated: false`.
- **Topology classes:** single-pass I/II/III, multi-pass, GPI-anchored, none. A GPI anchor
  counts as extracellular. A Golgi lumenal domain does not.

Validation:

- **Live, S1–S3** (`live_harness.py`, the real report stage, no pipeline run):
  - **S1:** 7+7+7 source fetches plus 1 CSPA download (checksum matched).
  - **S2:** 0 fetches; output identical.
  - **S3:** disabled means no retrieval and no record change. `prioritized_targets.tsv` is
    byte-identical to `baseline_v1` for both panels, with and without the surface evidence
    attached.
  - 0 LLM calls, $0.00.
- **Fixture vs live:** the live output equals the fixture-built output for all seven genes.
- **Unexpected observation:** CD276 has 5 CSPA detections in primary samples as well as 31 in
  cell lines. Recorded as an observation, each labelled.
- **Suite:** 559 tests: 516 before Phase 2, plus 43 in `tests/test_surface.py`.

Open:

- Your inspection of the CD276, GPC2 and FGFR4 records (the pass criterion).
- Antigen density and patient-tumour surface expression stay open questions; no source here
  measures them.

### Phase 3 — MCP server (3A done; 3B deferred until after Phase 7)

Phase 3A must be in place before 3B. Each needs your explicit GO.

#### Phase 3A — read-only MCP server

- **Files:** `mcp_server.py` (new), `requirements.txt` (adds the `mcp` package; installing it
  needs your OK), tests.
- **Read-only tools:** the existing `list_runs`, `get_gene_annotation`, `get_priority_ranking`,
  `explain_safety_flag` and `search_cached_genes` (`src/agent_tools.py`). New:
  - `get_decision_trace` (`manifests`)
  - `get_run_provenance` (`run_config.json`, evidence)
  - `compare_runs` (new: diff two runs' rankings and scored fields)
  - `get_profile_comparison` (wraps `scripts/compare_profiles.py` logic)
  - surface evidence as it is stored, including `interpretation`. A tool must not turn a
    field's `ok` status into a surface call.

  `get_critic_report` and `get_evidence_gaps` arrive with Phases 5 and 7.
- **Rule:** read-only tools never trigger a paid call, a pipeline run or an external fetch.
  Tested by patching the network and LLM layers to fail.
- **Cost:** $0.
- **Pass:** a client answers "why is FGFR4 penalized in the last RMS run" from these tools
  alone; the tests pass.

**Status (2026-12-07): approved and committed** (`9d72e9f`, `1201cd3`); close-out corrections
uncommitted. Reference: `docs/MCP.md`; demo: `docs/experiments/2026-12-phase3a/`.

- **Built:**
  - `mcp_server.py`, on mcp 2.3.0 (`MCPServer`, stdio; pinned `mcp==2.3.0`, installed with
    your approval).
  - 8 read-only tools from `src/agent_tools.py:build_read_only_tools()`, each registered once
    (tested), with argument descriptions in the MCP schema:
    1. `list_runs`
    2. `get_gene_annotation`
    3. `get_priority_ranking`
    4. `explain_safety_flag`
    5. `search_cached_genes`
    6. `get_decision_trace`
    7. `get_run_provenance`
    8. `compare_runs`
  - Surface evidence is served by `get_gene_annotation`; there is no dedicated tool.
- **Not built:** `get_profile_comparison`. The script writes into the run directory, and no
  run has its output.
- **Fixed on the way:**
  - Run ids: named runs (`YYYYMMDD_<name>`, e.g. `20261207_phase1_B`) were invisible.
  - Ordering: "latest" now uses the recorded `started_at`, not the name.
  - Symlinked run directories that escape `outputs/runs/` are refused, and skipped when
    listing. Shared with the launcher's history list.
- **Security remediation (close-out):** `run_config.json` recorded the NCBI key and email,
  and the launcher offered it for download.
  - It now records an allowlist (`src/cache/fields.py`).
  - The 11 historical files were sanitized by `scripts/sanitize_run_configs.py`, which kept
    the original Phase 1 config hashes in each file.
  - The launcher serves a credential-free copy and never sends the values to the form.
  - The credentials were never in a cache key. Tests: `tests/test_run_config_security.py`.
- **Data on disk:** no production run contains surface evidence; none enabled it. Ranking
  invariance with surface evidence was shown by the separate Phase 2 experiment (S3), not by
  any production run.
- **CSPA metadata:** the source sample type, sample description and disease are now separate
  fields. "primary" is never a disease (SDM4/5/34/104).
- **Demo:** a scripted SDK client over stdio, with the server in a network namespace.
  - 68 tool calls; 0 external requests possible; 0 model calls.
  - `outputs/` unchanged (781 files fingerprinted).
  - The 2 errors are the deliberate traversal probes.
- **Suite:** 609 tests at the Phase 3A checkpoint (559 + 38 MCP-server, 10 webapp run-id/symlink and 2 Phase 2 close-out). After the close-out corrections: **627** (+14 run-config security, +1 MCP argument descriptions, +3 CSPA sample metadata).

#### Phase 3B — execution authorization and monetary budgeting

**Deferred (2026-12-07):** it runs after Phase 7 and before Phase 8. Until it is built and
approved:
- no execution-capable MCP tool
- no autonomous spending

- **Prerequisite (§3a):** the Batch API, `AUTO_UPDATE_SYNONYMS` and `agent_cli.py` report into
  the cost ledger, and transport failures of unknown cost are flagged. Until then, no dollar
  cap may claim to cover them.
- **Execution tool:** `run_pipeline_for_genes` only. Over MCP there is no stdin confirm, so:
  - approval comes from the **user**, via MCP elicitation or a user-set server ceiling (§3a)
  - `approved_budget_usd` maps to a **code-enforced** dollar cap built in this phase
  - a model-supplied argument alone is never approval
- **New:** the dollar-cap mechanism (`RunStats` spend checked before each call), with tests
  that a run stops at the cap and that unknown-cost calls count against it.
- **Cost:** $0 to build. Any live run needs your approval of a stated budget, once per run.
- **Pass:** a run started over MCP stops at the approved cap; a run without user approval
  never starts.

### Phase 4 — Claim-level provenance (design note first)

**Design note written (2026-12-07):** [`docs/PHASE4_CLAIM_PROVENANCE.md`](docs/PHASE4_CLAIM_PROVENANCE.md).
- **Recommendation:** option B, in two steps:
  - B-det, $0
  - B-model, about $0.40–0.70
- **Phase 4-INJ:** about $0.60–0.85, as a separate step.
- **Correction to the brief:** the extract cache records hold neither their source nor
  PMIDs. The source is recoverable deterministically: 27/27 extractions mapped by
  re-rendering their request hash.
- **Option B approved (2026-12-07)** in separate stages: 4A (B-det), 4B (B-model) and
  4-INJ, each approved on its own.
- **Phase 4A (B-det) implemented, uncommitted:**
  - Code: `src/claims.py`, plus the claim stage in `pipeline.py`.
  - Flag: `ENABLE_CLAIM_PROVENANCE`, default off.
  - Report-only cache layer: `claims/`, schema `claim_provenance/1`, rules v1.
  - Tests: `tests/test_claims.py`, 29.
  - Offline pilot: [`docs/experiments/2026-12-phase4a/results.md`](docs/experiments/2026-12-phase4a/results.md).
    - 520 claims.
    - Lineage recovered for 507.
    - Literature attribution: 85 claims to exactly one PMID, 40 kept ambiguous.
    - 154 claims left for B-model.
    - The 27/27, 264/274 and 30/32 figures were reproduced.
  - Records, `SCORED_FIELDS`, rankings and decision keys are unchanged.
  - **Evidence type is not assigned.** It is recorded as `not_established`, and is left to
    B-model or Phase 5. The sources hold no GO evidence codes and no OpenTargets
    evidence-type breakdown.
- **Phase 4-INJ is still separate and not started.** Hardening the extraction and merge
  prompts changes every primary extraction and merge request hash, so the extract and merge
  caches miss. It needs an `EXTRACT_PROMPT_VERSION` bump and may regenerate the annotations
  themselves, which would also regenerate claim IDs whose text changes. Those prompts were
  not touched in 4A.

- **First deliverable:** a design note comparing:
  - **(a)** replacing the primary schema: re-extract everything, every cache invalidated, baseline risk
  - **(b)** a parallel report-only claim layer: one new LLM call per gene over **cached**
    abstracts and structured snapshots; no change to the primary records or baseline
  - **(c)** versioned optional claim fields in `ANNOTATION_TOOL`: a prompt version bump and
    re-extraction, but a single pass
  
  All three stay on the table. The provisional lean is **(b) as the pilot**: additive,
  cheapest, no baseline risk. **Wait for your choice.**
- **What (b) must be:** it breaks the **existing** merged annotation down into claims and
  attributes each claim to retrieved evidence (PMIDs, source IDs, quotes). It must **not**
  generate a new annotation. A claim with no supporting evidence found is recorded as such,
  never dropped or rewritten.
- **If (b) is chosen,** the extraction and merge prompt hardening becomes Phase 4-INJ (§3).
- **Requirements whichever option is chosen:**
  - provenance survives extraction **and** merging
  - claim dedup keeps the union of citations
  - every cited ID must exist in that gene's retrieved evidence (rejected otherwise, never invented)
  - each claim has an evidence type: RNA, protein, functional or clinical, plus pan-cancer or disease-specific
  - backward-compatible readers
  - baseline regression tests
- **Bundled:** the untrusted-text clause for the extraction and merge prompts (§3), if (a) or (c) is chosen.
- **Cost:** (b) ≈ $0.04–0.08 per gene ≈ $0.40–0.70 for RMS + NBL (9 genes). (a) or (c) ≈ $1.0–1.3
  (re-extract 9 genes plus merges, with larger outputs). Approved before running.
- **Pilot:** RMS and NBL only.

### Phase 5 — Critic

- **5a, deterministic checks (free):**
  - identity mismatch (HGNC/Entrez/UniProt axes)
  - invalid or missing PMIDs
  - small denominators (cBioPortal, DepMap; configured threshold)
  - missing evidence treated as negative (evidence statuses)
  - evidence-type mismatch (needs Phase 4 types)
  
  New file: `src/critic.py`. It only adds report flags; it never edits claims.
- **5b, labeling template:** 50 claims from Phase 4, targeting about 15 supported, 10 partial,
  10 unsupported, 5 contradicted and 10 unverifiable, enriched for hard cases. Written as a
  file for you to label. **STOP until the labels are back.**
- **5c, model-based checks:** check claims against cached abstracts. Verdicts: `supported`,
  `partial`, `unsupported`, `contradicted`, `unverifiable` (abstract-only access means many
  claims are unverifiable, not unsupported). Report precision, recall, macro-F1, per-verdict
  results and the false-reassurance rate, **marked as pilot**. A 100-claim held-out set is
  needed before any non-pilot claim.
- **Cost:** 5a $0; 5c ≈ $0.02–0.05 per gene, under $0.50 for the pilot.

### Phase 6 — Confidence calibration pilot

- Test whether model confidence tracks claim correctness (5b labels), per model. This is the
  open question blocking the Sonnet 5.5 move.
- Keep `CONFIDENCE_THRESHOLD_BY_MODEL` unless a replacement wins on independent data.
  Claim verification, evidence quality and model confidence stay separate: **no new single 0–1 score**.
- **Cost:** about $0 (analysis on existing labels and records).
- **Limitation:** 50 labels allow a pilot only.

### Phase 7 — Critic-guided investigation

- **Precondition: the gap lifecycle is defined and tested before any Phase 7 action ships (A8).**

| State | Meaning |
|---|---|
| `open` | Critic raised the gap; no action yet |
| `investigating` | An eligible action is running |
| `resolved_supported` | New evidence supports the claim |
| `resolved_refuted` | New evidence contradicts the claim. **This counts as resolution** |
| `partially_resolved` | Part of the claim is settled |
| `unresolved` | Actions ran, but the question is still open. **More papers without an answer is not resolution** |
| `source_unavailable` | The data source needed was down, inaccessible or not covering the gene |
| `budget_exhausted` | The budget ran out before an eligible action could run |
| `no_eligible_action` | No action on the menu can address this gap |

  Each gap ends in exactly one terminal state (any state except `open` and `investigating`),
  recorded with the actions taken and their evidence. Phase 7 metrics (gap resolution rate,
  cost per resolved gap) count only `resolved_supported`, `resolved_refuted` and
  `partially_resolved`.

- Critic gaps map **deterministically** to eligible `(action, param)` pairs
  (`GAP_ACTION_MAP`); the LLM picks only among those.
- **Candidate actions, each gated on a confirmed data source before it's added:**

| Action | Candidate source | Status |
|---|---|---|
| `retrieve_full_text` | Europe PMC / PMC open-access full text | to verify |
| `search_contradictory_evidence` | PubMed query built from the claim's opposing role | to verify |
| `search_protein_validation` | HPA / CSPA surface evidence (Phase 2, built), plus PubMed for flow-cytometry papers | surface part built (Phase 2) |
| `search_disease_specific_evidence` | PubMed query restricted to `DISEASE_TERMS` | to verify |
| `search_normal_tissue_liability` | GTEx (already) + HPA normal-tissue IHC | partly existing |

- **Cost:** about $0.05–0.15 per gene that fails the pre-check; budget set per run.
- **Pass:** gaps get resolved at an acceptable cost per resolved gap; all invariants hold.

### Phase 8 — Disease-level supervisor (only if Phase 7 shows measurable value)

- **New file:** `src/supervisor.py`, an explicit state machine:
  `INITIALIZED → DISCOVERY → CANDIDATE_TRIAGE → PANEL_PROPOSED → AWAITING_APPROVAL →
  ANNOTATION → CRITIQUE → BOUNDED_REINVESTIGATION → FINALIZATION → COMPLETED`.
  Terminal states: `BUDGET_EXHAUSTED`, `INSUFFICIENT_EVIDENCE`, `FAILED`, `CANCELLED`.
- **You write the modality specs** (required evidence, supporting evidence, budget caps,
  scoring profile). The supervisor never changes the modality, profile, weights, thresholds,
  safety penalties, required evidence or budget.
- **Discovery results must be cached for replay** (`src/discovery.py` calls OpenTargets live today).
- Decision-readiness (is the required evidence present?) is reported separately from the deterministic rank.
- **Cost:** about $0.09 per gene cold + Phase 7 costs; "Osteosarcoma, CAR-T" with 15–20 genes ≈ $2–4.
- **Pass:** a shortlist is produced end to end and reproduces exactly from cache.

### Phase 9 — Benchmark

- **Configurations:** baseline; Phase 1 loop only; full V2. Component ablations (actions,
  critic, supervisor) are added if budget allows.
- **Metrics:**
  - evidence completeness against the modality spec
  - citation correctness
  - unsupported-claim and contradiction detection
  - gap resolution rate
  - cost per resolved gap
  - unnecessary-action rate
  - runtime
  - scoring invariance (must be exact)
- **Reproducibility, two ways:** exact cache replay, and variability across fresh cold runs.
- **Ranking quality is exploratory only** until `controls.json` is curated. The report-only
  components cannot change ranking by design.
- **Output:** a results table in `docs/AGENTIC.md`.
- **Cost:** ≈ $3–6 (repeated cold runs for variability). Approved before running.

---

## 5. Dependencies

```
Phase 1 ──► Phase 2 ──► Phase 3A ──► Phase 4 ──► Phase 5 (5a ► 5b ► labels ► 5c)
                                                    │
                                                    ├──► Phase 6
                                                    └──► Phase 7 ──► Phase 3B ──► Phase 8 ──► Phase 9
```

Execution order (revised 2026-12-07): 4, 5, 6, 7, 3B, 8, 9.
- Phase 3B (execution authorization and the dollar cap) must be in place before Phase 8,
  whose supervisor starts annotation runs.
- No phase before it may add an execution-capable MCP tool or spend autonomously.

## 6. Out of scope for V2

- Paralog actions
- A second cBioPortal cohort framed as replication (patient overlap between studies can't be verified)
- STRING at threshold 400
- New alias-search or refusal-retry actions (both already exist: `src/fetchers/pubmed.py`
  aliases, `REFUSAL_FALLBACK_MODEL`)
- GEO/TCGA pipelines
- Hypothesis agent
- LangGraph or CrewAI
- Repo restructuring
- LLM-controlled scoring

## 7. Data you need to provide along the way

- **Phase 1:** budget approval.
- **Phase 4:** the option choice (`docs/PHASE4_CLAIM_PROVENANCE.md` §8).
- **Phase 5b:** labels for 50 claims (and later about 100 more for a held-out evaluation).
- **Phase 8:** modality specs.
- **Phase 9:** a curated `controls.json` if ranking quality is to be more than exploratory.

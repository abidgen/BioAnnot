# Agentic Conversion + Drug-Discovery Modalities — Implementation Plan (v3, fully revised)

## Context

The pipeline today (`pipeline.py`) runs a **fixed** per-gene sequence: fetch PubMed+UniProt+OpenTargets
→ 3 forced-tool-use LLM extractions → confidence gate → merge → deterministic pathway reconciliation →
structural attach (tractability, known drugs) → enrich (STRING, GTEx, CellxGene). The user wants a
**multi-agent system** (specialist agents + an orchestrator deciding what to investigate per gene)
widened into a fuller drug-discovery pipeline with cBioPortal, ChEMBL, DepMap, and ClinicalTrials.gov.

**This plan went through two independent adversarial reviews before any code was written**, both of
which found real, verified problems — not style nits. Round 1 (external) found: a stale-cache bug where
changing one source's config could serve stale evidence from another; an underspecified adaptive-cache
lookup; rankings depending on orchestrator investigation policy; underspecified cBioPortal statistics;
a centrality-collapse bug where any new edge type changes existing scores; DepMap needing
disease-selectivity; a real `async`-wrapping-`sync`-client bug in `src/llm.py`; and several factually
wrong claims about existing fetcher behavior. Round 2 (independent Opus review, verified against
source and the authoritative Claude API reference) found that **the recommended target models
(`claude-sonnet-5-5`, `claude-opus-5-5`) reject this codebase's entire forced-tool-use call pattern
outright**, that no current-generation model accepts `temperature` any more (a live risk to the
*existing* pipeline, independent of this redesign), plus ~30 further findings on cache-key correctness,
evidence/scoring-policy leakage, orchestrator failure modes, and domain-statistics specifics (verified
against cBioPortal/DepMap/ChEMBL's own documentation, including one concretely checked case: the
approved drug dinutuximab beta targets GD2, not the gene symbol a naive lookup would key on).

This version folds in every finding from both rounds. It is long because the findings were real and
specific; each section below says exactly what changed and why.

The user develops on **Linux**, same folder — no Windows work needed.

**First delivery, in order — this is the actual starting checklist, not aspirational:**
1. Save this plan as `PLAN_AGENTIC_CBIOPORTAL.md` at the repo root.
2. Capture frozen baseline annotation/score fixtures from the current pipeline (before any other
   code changes) — the reference point every later "did this change anything" test compares against.
3. Inspect and pin the **actual Linux runtime's** installed `anthropic` SDK version / API-version
   header (Step 0a) — don't assume; check it.
4. Implement Step 0b (the structured-output adapter) and Step 1d (explicit async-client lifecycle),
   each with its own focused tests, as one reviewable change.
5. Review that change on its own before starting the Step 1 cache migration — don't bundle it with
   cache work. Cache migration ships as its own tested release, before Step 2's cBioPortal work.

This is approval of the design direction, not a claim that it works yet — each of the above still
needs to be built and verified against its own acceptance tests.

---

## Step 0 — URGENT prerequisite: the forced-tool-use architecture doesn't work on current models

Verified against the authoritative Claude API reference. Blocks everything below, and part of it is a
live risk to the pipeline **as it runs today**, unrelated to this redesign.

1. **`tool_choice: {type: "tool"/"any"}` (forced tool use) returns a 400 on `claude-sonnet-5-5`,
   `claude-opus-5-5`, `claude-fable-5-1`, `claude-mythos-5-1`.** `src/llm.py:call_tool` forces this on
   every call (`llm.py:77`); `extractor.py`, `merger.py`, `batch_pipeline.py` all depend on it. **Only
   `claude-haiku-5-5` still accepts forced tool use** among the 5.5-family models.
2. **No current-generation model accepts `temperature`.** Sonnet 5.5/Haiku 5.5 400 on any non-default
   value (so the pipeline's `temperature=0.0` is rejected); Opus 5.5 removes the parameter outright.
   **Independent of this plan:** as of API version `2026-10-21`, sending `temperature` at all 400s on
   *every* model, including the pipeline's current `claude-sonnet-4-6`. `requirements.txt:1` pins
   `anthropic>=0.40.0` with no upper bound — a routine `pip install -U anthropic` could break production
   today. **Flagged to the user as a live issue to fix now, independent of this plan's timeline.**
3. **`call_tool`'s existing temperature-rejection fallback** (`llm.py:31-34`, matches "temperature" +
   "deprecated" in the error text) **will not catch the new rejection** — the 2026-10-21 cutover rejects
   `temperature` outright with different wording, so the existing retry-without-temperature logic may
   silently fail to trigger.
4. **`cache_control` on every tool schema risks the 4-cache-breakpoint-per-request limit** —
   `call_tool` marks every tool ephemeral (`llm.py:75-76`); a call with 4+ tools (plausible once the
   orchestrator's toolset grows) would 400.
5. **"bio" is an explicit refusal category on `claude-sonnet-5-5` and `claude-opus-5-5`**
   (`stop_reason: "refusal"`, HTTP 200 — not an exception). This pipeline's entire content is cancer
   gene/pathway/drug annotation — a real risk once migrated.
6. **The `call_tool` docstring's claim is wrong** ("models that reject temperature decode
   deterministically by default") — not verified anywhere and should not be relied on; strike it.

**Before treating the current deployment as broken, record what's actually pinned**: the live-today
risk in finding 2 depends on the pipeline's *actual* installed `anthropic` SDK version and the API
version it sends — check `pip show anthropic` and whether any `anthropic-version` header is pinned
before assuming the worst. If the installed SDK predates the `temperature`-rejecting API version, the
pipeline is fine *today* and the urgency is "pin before the next routine upgrade," not "broken right
now." Record the checked combination in the fix's commit message either way.

### Fix — three separate releases, not one, so timing/risk don't get mixed together

- **0a (ship immediately, zero behavior change):** check and pin the actual `anthropic` SDK version /
  API-version header currently in use; add the SDK version bound to `requirements.txt`. No model or
  protocol change — this just stops a routine `pip install -U` from being able to break production.
- **0b (a protocol migration, model held fixed — not "behavior-preserving"):** the output-protocol
  migration below (structured outputs for record-producing calls, dropping `temperature`, the five
  distinct failure outcomes, the refusal-rate measurement) — still on `claude-sonnet-4-6`, so the model
  doesn't change, but dropping `temperature` and switching the call pattern genuinely can change output
  content/quality even on the same model. Compare before/after using Step 6's axis-2 quality checks
  (schema validity, confidence ranges, grounding), not an assumption that nothing changed.
- **0c (a separately evaluated decision, after 0b is proven):** moving model defaults to the 5.5
  family (the Model Selection table below) — only once 0b has been running cleanly and the measured
  refusal rate is known, not bundled into the same release as the protocol migration.

  > **Status 2026-12-06 — code ready, model move not made.** Built and mock-tested:
  > `src/models.py` (per-model prices and request behaviour), `LLM_EFFORT`,
  > `THINKING_HEADROOM_TOKENS`, a client-side `REFUSAL_FALLBACK_MODEL` (the 5.5 server-side
  > fallback skips `bio` declines and the Batch API rejects it), per-model run cost, and
  > `CONFIDENCE_THRESHOLD_BY_MODEL`. Measured on 5 RMS genes: 0 refusals on Sonnet 4.6 and on
  > Sonnet 5.5 (effort `low`); Batch API path verified (5/5 + 5/5, final pass 0 live calls).
  > **Blocker:** Sonnet 5.5 self-rates confidence lower (UniProt/OpenTargets 0.40–0.60 vs
  > 0.62–0.88), and confidence multiplies the composite, so its scores and ranking shift
  > (unmerged single-source genes rank up). Defaults stay on `claude-sonnet-4-6` until
  > confidence's role in scoring is decided and 5.5 is checked against the control set.

- Stop sending `temperature` entirely, everywhere, now — reproducibility must come from the cache
  design (Step 1), not decoding determinism, which no current model offers.
- **Use native structured outputs (`output_config.format`) for calls that only ever produce a record —
  extraction, merge, synonym generation, and the Step 5 orchestrator's decision calls** — rather than
  `tool_choice: "auto"` + `strict` + a "please call this tool" instruction + a no-tool-call retry. None
  of these calls execute a tool; they produce structured JSON, which is exactly what structured outputs
  is for and avoids inventing a tool-calling convention for something that isn't a tool call. **Reserve
  `tool_choice: "auto"` + `strict: true` tool schemas for Step 7's conversational interface**, where the
  model is actually choosing whether and which tool to invoke.
- **Count cache breakpoints across the whole request, not "tool count"** — the system block plus every
  marked tool share one 4-breakpoint budget; mark only the blocks that actually need independent
  caching (e.g. the system prompt) rather than every tool schema by default.
- **Treat refusal, truncation (`stop_reason: "max_tokens"`), missing output, schema-validation failure,
  and transport failure as five distinct outcomes**, not one generic error path — each needs a different
  response (retry, widen `max_tokens`, re-prompt, etc.).
- **A refusal is not automatically a transient failure to retry on every warm run** — record it as an
  unsuccessful attempt (the `"refused"` status), preserve whatever upstream work already succeeded for
  that gene, and apply a deliberate, explicit retry policy (e.g. retry once with light rephrasing, then
  stop and surface it for human review) rather than silently re-attempting it indefinitely.
- **Don't overweight the risk, measure it**: "bio" being a refusal category doesn't mean ordinary cancer
  gene/pathway annotation will routinely trigger it. Before and after migrating, run a representative
  sample of real extraction/merge requests and measure the actual refusal rate rather than assuming it's
  high.
- Pin the `anthropic` SDK to a tested version range in `requirements.txt` as part of this fix.
- Remove the false "decodes deterministically" docstring claim.
- Must land **before** Step 5 (more calls per gene = more exposure) and before any model-default change.

### Tests

- `tests/test_llm.py` — mocked `stop_reason: "refusal"` handling (recorded as `"refused"`, not
  auto-retried); the five distinct outcomes (refusal/truncation/missing-output/schema-failure/transport
  failure) each produce a distinguishable result; structured-outputs path used for extraction/merge/
  synonym/decision calls, `auto`+`strict` reserved for the Step 7 CLI; a request doesn't exceed the
  4-breakpoint limit regardless of tool count.

---

## Model selection (revised)

**Do not move pipeline defaults to the 5.5 family until Step 0 has landed and been tested end-to-end.**

| Role | For now (pre–Step 0) | After Step 0 |
|---|---|---|
| `extraction_model` / `merge_model` | Stay on `claude-sonnet-4-6` — the only generation here confirmed to still accept forced `tool_choice` **and** `temperature` | `claude-sonnet-5-5` |
| `adaptive_judge_model` (Step 5) | N/A yet | `claude-sonnet-5-5` |
| `discovery_triage_model` (Step 8) | N/A yet | `claude-haiku-5-5` — cheapest, and the only 5.5-family model that still accepts forced tool use today |
| `chat_model` (Step 7) | N/A yet | `claude-sonnet-5-5`, user-configurable to `claude-opus-5-5` |
| `disease_term_model` / `census_tissue_model` / `synonym_model` (existing config fields, not previously listed) | Stay on current default | Same Step 0 migration applies — these also call `call_tool`/their own client and need the same fix |

`claude-opus-5-5` stays a user-selectable upgrade, not a default. Treat the model-generation switch
itself as **its own evaluated step** (Step 6) — hold the model fixed while comparing scoring profiles,
or a formula change and a model change get conflated in the comparison.

---

## Step 1 — Foundations: evidence contracts, named caches, gene identity, the async fix

Everything here must land before any new data source, because it fixes correctness problems the new
sources would otherwise inherit and compound.

### 1a. Evidence status contract

`src/evidence.py` (new): `EvidenceStatus = Literal["ok", "observed_zero", "unavailable",
"not_profiled", "skipped", "failed", "refused"]`. Every `attach_X(merged, raw) -> dict` records this
alongside its data: `merged["cbioportal"] = {"status": "ok", "data": {...}}`.

**Status semantics are per-source, not generic** (Round 1 finding B4, confirmed): zero PubMed abstracts
found is `unavailable` (absence of evidence), not `observed_zero`; a gene missing from the CellxGene
census is `unavailable`; a cBioPortal gene not covered by a study's panel is `not_profiled`; an actual
zero-alteration-count result for a profiled gene is `observed_zero`. Get this right per source — do not
generalize the states to the same meaning everywhere.

**Transient failures must never be cached as permanent** — but `"failed"` and `"refused"` need
different handling, not one blanket rule (an earlier version of this plan conflated them, contradicting
Step 0's deliberate refusal-retry policy). **Keep two separate records**: an **attempt-history log**
(every call made, including refusals, with outcome and timestamp — used for audit and for Step 0's
deliberate retry policy, e.g. "retry once with light rephrasing, then stop and surface for human
review") versus the **evidence cache** (the four/five layers above), which only ever holds usable
results. A `"failed"` transient error produces no evidence-cache entry at all, so the next run simply
retries (a clean miss) — this is the GTEx regression case below. A `"refused"` outcome also produces no
evidence-cache entry, but it is *not* auto-retried on every subsequent run either — the attempt-history
log is what Step 0's deliberate policy consults to decide whether/when a re-attempt happens, so a
refusal doesn't silently loop forever nor silently vanish. Concrete regression case to guard: today, a
GTEx download failure makes `_load_gtex` return `None`, every gene gets a no-penalty safety assessment,
and that gets cached indefinitely because GTEx availability isn't in any cache key
(`gtex_safety.py:97-103,117,157-158`; `pipeline.py:724-737`) — a tier-1 gene (e.g. FGFR4 in the RMS run,
normally ×0.60) would stay unpenalized on every subsequent warm run. Fix this specific case as the
regression test for the `"failed"` half of the rule.

**`compute_priority_scores` must branch on status explicitly, per term, not coerce to `0.0`
generically** (finding A5) — and two existing terms already violate "missing → 0.0" in ways that need an
explicit decision, not a silent fix:
- **Safety is multiplicative**: a missing GTEx assessment today defaults to `safety_penalty = 1.0` — the
  *best* possible case, not a neutral or worst one (`network.py:288`). "Missing evidence contributes
  0.0" doesn't apply to multiplicative terms at all; define the missing-data behavior per term,
  additive and multiplicative separately, explicitly.
- **The documented `druggability_notes` fallback is dead code today**: `attach_tractability` always
  writes a non-empty dict (`tractability.py:106-111`), so the `if tractability` branch
  (`network.py:265-268`) always wins and the fallback is unreachable; the existing unit test only passes
  because it hand-builds `tractability={}`, a shape the live code never produces (`test_network.py:137`).
  Fixing either of these changes today's baseline scores. **Decide explicitly, don't drift into it**:
  either (a) freeze current behavior byte-for-byte as `baseline_v1` (Step 6) and put both fixes in a new
  profile, or (b) fix them now and re-baseline — but pick one and say so in the commit, because Step 6's
  "`baseline_v1` is byte-identical to today" acceptance test (see Step 6) depends on which you chose.

**`evidence_coverage`** (finding B4): compute it only over sources that actually feed the score (never
discretionary/report-only ones, or it becomes policy-dependent — ties to Step 5a below) and report it as
**per-term status columns**, not one unweighted fraction (a single number hides *which* term is
missing). Never renormalize weights per-target based on coverage — that makes scores incomparable across
targets with different coverage; missing evidence contributes a documented, fixed value to its term
(per the per-term policy above), and the status columns tell the viewer how much to trust it.

### 1b. Named, versioned cache records — request identity vs. result identity, five layers

A cache key built only from request/query parameters is wrong even with everything above fixed: a
**refresh with unchanged parameters can still return different evidence** (STRING re-run with the same
gene/threshold can return different interaction partners if STRING's database updated; an LLM call with
an identical rendered request can return a different response, since no current model offers
deterministic decoding — Step 0). The fix is to track **two separate identities per layer** — what was
asked for, and what came back — rather than one key that conflates them:

```
source_query_key     → identifies WHAT was requested   (query params + adapter version)
source_content_hash  → identifies WHAT CAME BACK        (hash of the returned data, timestamps/transport
                        metadata excluded)
llm_request_hash     → identifies the full EFFECTIVE request (rendered prompt + model + schema +
                        max_tokens + reasoning/effort settings + relevant API version — everything that
                        can change the output)
llm_result_hash       → identifies the VALIDATED result returned
assembly_key          → depends on the CONSUMED result/content hashes, never on request keys directly
```

Five layers, using these:

```
Source snapshot cache     outputs/cache/sources/{source}/{gene}_{source_query_key}.json
    Per (source, gene). Payload: {schema_version, status, fetched_at, source_content_hash,
    source_version_observed, data}. A re-fetch under the SAME source_query_key that returns the SAME
    source_content_hash is a true cache hit downstream; a changed content_hash under an unchanged query
    key is a real, valid cache miss for every consumer of that data — this is the case the original
    design missed entirely.
    FRESHNESS POLICY (explicit, not implied by `fetched_at` alone): each source declares either a TTL
    (e.g. STRING/OpenTargets/UniProt data treated as fresh for N days before a warm lookup is allowed to
    serve it) or an explicit "frozen snapshot" policy (e.g. cBioPortal's panel data, see below, is
    pinned to the run that fetched it and never silently refreshed mid-analysis). Recording `fetched_at`
    with no expiry rule — the original draft's gap — means a live-source snapshot never contractually
    goes stale; pick one of the two policies per source and write it down.

Panel snapshot cache      outputs/cache/panels/{source}/{study_or_panel_key}.json
    cBioPortal's cohort-level data (needed for pairwise co-occurrence stats) covers the WHOLE gene
    panel — sharing a key with per-gene data would mean adding one gene to the run changes every other
    gene's key. Keyed by study + gene SET + adapter version, with its own source_content_hash and the
    frozen-snapshot freshness policy (panel data must not change out from under an in-progress pairwise
    analysis).

LLM extraction cache      outputs/cache/extract/{gene}_{llm_request_hash}.json
    One record per ACTUAL LLM call (PubMed / UniProt / OpenTargets extraction are three separate
    records, not one bundled per gene), keyed on llm_request_hash (the rendered request, not upstream
    fetch params) — PubMed's abstract ORDER is part of that render and must never be reordered before
    hashing, since order decides what survives EXTRACTION_MAX_WORDS truncation. Payload includes
    llm_result_hash + the validated extraction. Concrete worked example to test against: `known_drugs`
    does NOT currently feed `_format_opentargets_text`'s rendered prompt — so a `known_drugs` change
    must NOT invalidate the cached OpenTargets extraction's llm_request_hash, which this design gets
    right automatically (since the hash is of the actual render) but is worth a named regression test.

LLM merge cache           outputs/cache/merge/{gene}_{llm_request_hash}.json
    NEW — the merge call gets its OWN cache layer, separate from assembly. Today, an assembly-cache
    miss reruns the merge LLM call before attaching any structural evidence (`run_gene`,
    `pipeline.py:929`) — so refreshing a report-only ChEMBL/trials section (which shouldn't touch
    scoring at all, per Step 5a) could still force a fresh merge call, and since no current model
    decodes deterministically, that reintroduces model-variance risk into supposedly-stable scored
    fields. Keyed on the merge call's own llm_request_hash (which depends only on the extraction
    results being merged, not on anything structural). Rebuilding attachments (tractability, cBioPortal,
    ChEMBL, etc.) from a cached merge result never re-invokes the merge LLM.
    **Single-source case, corrected**: `merge_annotations`' existing `n==1` shortcut (`merger.py:410-418`)
    makes no LLM call, but it is NOT a literal passthrough of the extraction — it still canonicalizes
    pathways against the Reactome reference, unions `source_pmids`, and sets `source_count`/`merged_at`.
    Treating its output as identical to the raw extraction's hash would be wrong. **Fix: move ALL of
    that deterministic postprocessing (pathway canonicalization, `source_pmids` union, `source_count`)
    out of the merge layer entirely and into the assembly layer, applied uniformly whether there was
    one source or several** — so the merge layer's job becomes exactly "the LLM merge call's raw result
    (n>1) or nothing (n==1, just pass the single extraction's own `llm_result_hash` through
    unmodified)," and assembly is the one place that ever does this normalization, for both cases alike.
    `merged_at` (a timestamp) stays out of every semantic hash, consistent with the freshness metadata
    rule above.

Assembly cache            outputs/cache/final/{gene}_{assembly_key}.json
    assembly_key = hash({merge_result_hash (the merge call's llm_result_hash, OR the single-source
    passthrough above), literature_pathways content (consumed directly by `reconcile_pathways`,
    `pipeline.py:1016`, REGARDLESS of whether PubMed's extraction passed the merge confidence gate — a
    gap in the original design: the merge result alone does not capture this input), every structural
    source's {source_content_hash, status} consumed, the Reactome-reference and synonym-map file
    fingerprints (preserving today's existing invalidation behavior at `pipeline.py:751-752`),
    merge/enrich config, an explicit assembly/reconciliation-logic version number}). Purely
    deterministic given those inputs — no LLM call in this layer. scoring_profile is NOT part of this
    key (Step 6 explains why).
    **Regression test to add**: change only the PubMed literature-pathway selections while holding the
    merge result fixed — assembly must recompute, proving this key actually depends on
    `literature_pathways` and not just the merge result.
```

`make_extract_key`/`make_full_key` (`pipeline.py:682-755`) get rewritten around this structure, now five
functions (`make_source_query_key`, `make_panel_key`, `make_extract_llm_request_key`,
`make_merge_llm_request_key`, `make_assembly_key`) instead of two. Implement the four request/snapshot
layers (source, panel, extraction, merge) as **one shared generic cache-storage helper**
(read/write/atomic-rename/freshness-check, parameterized by layer name and key scheme) rather than five
independently-coded storage systems — the layers differ in what they key on, not in how they're stored.

**The final-cache fast-path must validate freshness AND dependency identity, not just match on key** —
two separate checks, both needed: (1) is each consumed source still within its declared TTL/
frozen-snapshot window (freshness), and (2) **does the assembly record's recorded dependency hashes
still match the currently-cached snapshots' content hashes** (identity) — a source can refresh *within*
its TTL window and still return different content, which the TTL check alone would miss. On an
assembly-cache hit, cheaply re-check both against local metadata before returning the record; only fall
through to live refetch/re-extraction if either check fails. **Regression test**: refresh a source
under the same query key, change its returned content, and confirm the old assembly record is rejected
even though nothing has gone stale by TTL.

**Reproducibility after a cache refresh — and this must hold on BOTH the cold and warm paths.** A
request-keyed cache can be overwritten by a later refresh under the same key, losing the exact evidence
an earlier run actually used. Rather than building a new immutable, content-addressed cache store,
**extend the pipeline's existing per-run artifact pattern**: widen `outputs/runs/{timestamp}/raw/
{gene}_raw.json` to include the consumed source snapshots and validated LLM results, not just the final
merged output. **Critically, this copy-into-the-run-directory step must run on a cache HIT too, not
only when live fetch/extract actually happens** — today's final-cache hit (`pipeline.py:948`) returns
immediately with no side effect; the revised path must still copy (or reference) the retained evidence
into this run's directory before the run completes, or most genes on a warm run would silently lose the
reproducibility guarantee entirely. **Acceptance test**: complete a fully-cached run, delete its shared
cache entries, and confirm its evidence is still inspectable from its own run directory. The shared
cache can then use a simple **age-based eviction policy** (not LRU — no access-time tracking is being
added, so name it for what it is) without any loss of historical reproducibility, since each run's own
directory already holds what it needs. Use atomic writes (temp file + rename, the existing pattern at
`gtex_safety.py:80-86`) for every cache write, shared and per-run alike, so an interrupted refresh can
never publish a partial record.

**FORCE flags, redefined per layer**: five layers need five-layer-aware semantics, or a re-fetch that
happens to return byte-identical content would silently stop re-extraction even under `FORCE_RERUN`
(since the extraction cache keys on rendered *request*, which wouldn't change if the source content
didn't). Define explicitly: `FORCE_RERUN` invalidates all five layers; a new `FORCE_REFETCH_SOURCES`
invalidates only source/panel snapshots (forces a live re-fetch; still reuses extraction/merge/assembly
if the re-fetched `source_content_hash` is unchanged); `FORCE_REMERGE` invalidates the merge and
assembly layers only, never extraction or source snapshots. A final-cache hit must still short-circuit
without loading every snapshot (today's fast path) — only a *miss* needs to walk down through the layers.

**`prune_stale_cache` (`pipeline.py:889-926`)** needs a real rewrite, not a tweak — but the run-local
snapshot fix above (reproducibility section) simplifies it considerably: since every run already keeps
its own copy of what it consumed, the *shared* cache no longer has to double as a permanent historical
record, so a simple **age-based eviction policy** (by `fetched_at`, not LRU — this project isn't
tracking access time), **applied uniformly across all five layers** (panel snapshots included — fix the
`{gene}_*` glob mismatch as part of this), is sufficient. No per-gene "exactly one current key" logic is
needed any more, and Step 5's execution manifests get the same uniform age-based treatment rather than a
bespoke unbounded-accumulation rule.

**Cache-field parity test, corrected**: not "exactly one layer per field" (too rigid — a field can
legitimately affect more than one layer, e.g. a model-name field affects both its own
`llm_request_hash` and is also recorded for provenance in the assembly payload). Instead: every
`PipelineConfig` field must have an **explicit, declared set** of cache layers it affects (possibly
more than one, never zero unless explicitly marked "doesn't affect caching"), verified by a test that
every field appears in at least one declared set or the "doesn't affect caching" allowlist. This is the
test that would have caught the *existing* gaps the review found: `pubmed_include_gene_field` isn't in
any extraction key despite changing the PubMed query (`pubmed.py:79-80`); `fuzzy_threshold` isn't in
`_FINAL_KEY_CONFIG_FIELDS` despite changing pathway canonicalization (`merger.py:30,174-177,364`);
`census_min_cells` isn't in the final key despite changing `cellxgene_score`; `max_tokens` is in no key
at all. Also bring the `refs/` side caches (disease terms, gene aliases, CellxGene's own
`{gene}_{tissue}`-keyed cache with no version component, `cellxgene.py:84-87`) into this same
discipline — fix the CellxGene side cache to key on `census_version` too, since it currently serves
stale-version data silently after a version bump (`pipeline.py:497` stamps the new version without
invalidating the old cached data).

### 1c. Gene identity resolution (new — finding B11)

Every source resolves a gene symbol differently today: UniProt uses `gene_exact` matching
(`uniprot.py:25`); OpenTargets takes the fuzzy top search hit with no symbol verification and silently
returns partial-GraphQL-error responses as if they were clean data (`opentargets.py:55-57,15-20`); GTEx's
reference uses ~2017-era HGNC symbols; CellxGene Census keys on `feature_name`; cBioPortal/DepMap key on
Entrez IDs, not symbols. **Add one explicit ID-resolution step per gene** (`src/gene_identity.py`, new) — resolve once per gene
per run into a **canonical identity record** holding the HGNC symbol plus every cross-reference
(Entrez ID, UniProt accession, Ensembl ID), **each individually validated against the source that
returns it, not assumed to chain cleanly one-to-one through the others** (a gene can have an ambiguous
or missing mapping on any one axis — e.g. a withdrawn/merged HGNC symbol, a UniProt entry split across
isoforms — and treating the chain as always-resolvable would silently misattribute data for exactly
those edge cases). Cache the resolved record, and have every fetcher consume it rather than re-deriving
its own mapping independently.
This is a prerequisite for Step 2's cBioPortal/DepMap work (both are Entrez-keyed) and for Step 3's
ChEMBL work (needs the UniProt accession).

### 1d. Fix `call_tool`'s blocking sync-call bug — correctly, with batch mode's constraints (revised per finding A9)

The original fix ("just use `AsyncAnthropic`") has real traps once batch mode is considered:
- **`get_client()` is also called by `batch_pipeline.py`** for the *synchronous* Batch API
  (`batch_pipeline.py:42,115,151,160,165`) — making it return an async client unconditionally breaks
  batch mode. **Fix: two accessors** — `get_async_client()` for `call_tool`'s live path,
  `get_sync_client()` (today's `get_client()`, unchanged) for batch's. Don't unify them.
- **Batch mode runs multiple separate `asyncio.run()` calls** (`batch_pipeline.py:100,101,103,113,193`),
  and `tests/test_llm.py` starts a fresh event loop per test (`test_llm.py:17-18`) — a module-level async
  client bound to one event loop breaks once that loop closes. **Fix: an explicitly-owned async client
  per run/event loop, constructed at the start of that run and closed on exit** (e.g. `main()` opens one
  `AsyncAnthropic()` as an `async with` for the whole run and threads it down, or `call_tool` constructs
  one per call if per-call cost is acceptable) — **not** a client cache keyed by `id(asyncio.get_running_loop())`,
  which risks `id()` reuse after a prior loop is garbage-collected and leaves no explicit close/cleanup
  path.
- **Un-blocking the event loop means requests become genuinely concurrent**, which will surface more 429s
  than today's accidentally-serialized behavior. Add an explicit LLM-call concurrency limiter (separate
  from `asyncio.Semaphore(config.semaphore_limit)`, which limits *genes*, not calls) before relying on
  this fix at scale.
- **Test the actual fix, not just that it doesn't crash**: a test that two concurrent `call_tool` calls'
  mocked I/O actually overlaps (e.g. both start before either finishes), not just "mocked async client,
  still passes" — the original test description didn't prove the event loop was unblocked.

### Tests (Step 1)

- `tests/test_evidence.py` — status enum; per-source status semantics (not generic); the
  missing-evidence-is-never-cached-as-permanent rule, with the GTEx-download-failure regression case
  specifically.
- `tests/test_cache.py` — full rewrite around the five-layer design; the assembly-key
  `literature_pathways` regression test (1b); the final-cache freshness-revalidation fix; the
  cache-field parity test; per-layer FORCE-flag semantics; a config change to one source leaves other
  sources' snapshots cached; the extraction-key cross-context-contamination case explicitly reproduced
  and fixed; age-based retention pruning applied uniformly across all five layers; the final-cache
  dependency-identity check (not just freshness) rejects a stale assembly when a source's content
  changed within its TTL window; a fully-cached run's evidence remains inspectable from its own run
  directory after the shared cache is cleared.
- `tests/test_gene_identity.py` (new) — resolution consistency across sources for a gene with known
  identity quirks (e.g. B4GALNT1, used in finding C4 below).
- `tests/test_llm.py` — `AsyncAnthropic` per-call/per-loop construction; batch mode's sync path
  untouched; concurrency-limiter test; the actual overlap test described above.

---

## Step 2 — cBioPortal: report-only, with a statistically defensible contract (revised per finding C1)

**New fetcher** `src/fetchers/cbioportal.py` — one explicit, configured study (`cbioportal_study`,
singular; no cross-study auto-selection in v1), explicit molecular profile types and alteration classes
enumerated in config, resolved gene identity (via Step 1c) feeding Entrez IDs.

- `fetch_panel_snapshot(genes, study, profiles) -> PanelSnapshot` — **one** call per run returning,
  for the whole target panel: per-gene profiled/altered sample counts (the correct denominator —
  "missing" is not evidence of wild-type, cBioPortal tracks whether a sample was profiled for a given
  gene/assay at all) AND the joint per-sample alteration matrix for pairwise stats. Goes into the Step
  1b **panel snapshot cache**, not the per-gene source-snapshot cache.
- **Sample-level correctness, not just denominator correctness:**
  - **Deduplicate to one sample per patient, deterministically and independent of which genes are in
    the panel** — e.g. a fixed rule like "earliest sample by collection date, ties broken by sample ID"
    applied the same way regardless of panel composition. This matters for the cache-invariance goal in
    Step 1b: if the dedup rule depended on which genes were requested, adding a gene to the panel could
    change which sample gets kept for an unrelated gene, silently changing that gene's frequency too.
  - **Do not automatically exclude hypermutated samples** — that changes the cohort being studied,
    which is a scientific decision, not a data-cleaning step. Use a prespecified, documented cohort
    policy (which samples are in scope and why), report whatever is excluded by that policy, and treat
    hypermutation filtering as an optional, explicitly-labeled **sensitivity analysis** alongside the
    primary result, never a silent default.
  - **Do not stratify pairwise analysis by a molecular subtype that is itself defined by one of the
    genes being tested** (e.g. stratifying by "MYCN-amplified vs. not" when MYCN is one of the two genes
    in the pair) — this can make the comparison degenerate or change what the test is actually measuring.
    Stratification by a genuinely independent covariate is fine; stratifying on the test subject is not.
- `per_gene_frequency(snapshot, gene) -> dict` — `{"status": "ok"|"observed_zero"|"not_profiled",
  "altered": int, "profiled": int, "frequency": altered/profiled}` (status options corrected to match
  Step 1a's contract exactly — a profiled gene with zero altered samples is `"observed_zero"`, not a
  bare `"ok"`), written into the **source snapshot** layer (derived per-gene summary) so adding a gene
  to the panel doesn't force this one's cache entry to change.
- `pairwise_stats(snapshot, gene_a, gene_b) -> dict` — jointly-profiled sample count; stored 2×2
  contingency table; **two-sided Fisher's exact test computed on the original, uncorrected counts**
  (corrected from the earlier draft: cBioPortal's own mutual-exclusivity tab has used two-sided Fisher
  tests since August 2023, so there is no "intentional divergence" to document — this pipeline's choice
  simply matches current cBioPortal practice); **separately**, a continuity-corrected odds ratio with a
  confidence interval, explicitly labeled as its own estimator distinct from the Fisher p-value, not
  conflated with it; **Benjamini-Hochberg FDR correction across all prespecified, eligible pairs** —
  for v1, the family is every pair that meets the minimum joint-coverage threshold, full stop; defer the
  earlier draft's idea of dropping pairs where "significance is structurally impossible" unless and
  until that filtering rule itself has a stated statistical justification, since "insufficient
  coverage," "a degenerate 2×2 table," and "low power" are three different conditions that idea
  conflated. Study-level results only, no cross-study aggregation in v1. Record the cohort descriptor
  (study name, size, cancer type, the prespecified cohort policy, why the study was chosen) alongside
  every result for provenance.
- **Reuse, don't force-fit, the report UI**: the existing Pathway Matrix renderer
  (`generate_report.py:654`) is built for pathway provenance tiers, not a pairwise statistical matrix
  with p-values/OR/CI per cell — build the pairwise view as its own small renderer that happens to sit
  near the Pathway Matrix tab, rather than assuming the existing one can be reused as-is (correcting an
  assumption from the earlier draft).

**Attach:** `src/cbioportal.py:attach_cbioportal(merged, per_gene_data) -> dict`, per Step 1a's status
contract. **Report-only — no scoring weight** (see Step 6 for why and when that could change).

**New `PipelineConfig` fields:** `enable_cbioportal`, `cbioportal_study`, `cbioportal_molecular_profiles`,
`cbioportal_min_profiled_samples`, `cbioportal_fdr_threshold` — all need `webapp/schema.py` entries.

### Tests

- `tests/test_cbioportal.py` (new HTTP-fetcher test, mocked — no prior template existed in this repo):
  one-sample-per-patient dedup is deterministic and panel-independent (adding a gene to the panel
  doesn't change another gene's kept samples or frequency); `not_profiled`/`observed_zero`/`ok` are
  three distinct, never-collapsed statuses; the Fisher p-value is computed on uncorrected counts while
  the continuity-corrected OR+CI is reported as a separate, clearly-labeled estimator; FDR correction
  changes which pairs are flagged vs. a raw p-value, applied across the full prespecified-and-eligible
  family; hypermutated-sample exclusion is opt-in and labeled as a sensitivity analysis, never silently
  applied by default.

---

## Step 3 — DepMap, ChEMBL, ClinicalTrials.gov: report-only, independently releasable

### 3a. DepMap — gene essentiality, disease-selective, with a real download discipline (revised per C2/B9)

- `src/fetchers/depmap.py`: **pin an explicit release** (`depmap_release` config field). **Download and
  load discipline, corrected** (finding B9): do NOT load "on first use" from inside concurrent per-gene
  tasks — that races multiple tasks into downloading the same multi-hundred-MB file on the event loop
  simultaneously. Load once in `main()`, before gene processing starts, with a lock and an atomic rename
  on download completion (mirrors the existing pattern at `gtex_safety.py:80-86`, just moved to the
  right place in the call graph instead of module-import time).
- Report **disease-matched-lineage dependency and other-lineage/pan-cancer dependency separately**, plus
  lineage sample counts and DepMap's own `common_essential` classification — a single pan-cancer mean
  would reward broadly essential housekeeping genes with no therapeutic window. The disease-context→
  DepMap-lineage mapping must be **explicit config**, not inferred.
- Pick and document ONE "dependent" definition (CERES or Chronos gene-effect score below a documented
  threshold) — they are different quantities and not interchangeable; report effect-size distributions
  with uncertainty given typically-small lineage sample sizes, not a bare mean.
- **Modality-conditioning is mandatory, not optional**, and modality must be classified by **the actual
  proposed intervention and its real target entity**, never by "this gene has a related antigen so
  treat the gene as antibody-class" (that was this plan's own mistake in an earlier pass — see the
  typed-relationship fix in 3c: B4GALNT1 the enzyme and GD2 the antigen are different entities with
  potentially different modality profiles; B4GALNT1 itself, as a glycosyltransferase, could in principle
  have small-molecule inhibitors, while GD2 is the antibody/CAR-T-appropriate entity — conflating them
  would misclassify B4GALNT1's *own* modality). Checked against the actual gene panels in CLAUDE.md's
  documented runs: the NB panel (MYCN, CD276, GPC2, B4GALNT1) and RMS panel (FGFR4, GPC3, CD276, MYOD1,
  SIX1) include several genes (CD276, GPC2, GPC3) that are themselves surface proteins directly
  antibody/CAR-T-targetable, where cell-line essentiality is largely irrelevant to therapeutic rationale
  — DepMap would systematically favor MYCN, an essential but currently undruggable transcription
  factor, over exactly those direct surface targets. **Any future promotion of essentiality into the
  composite score (Step 6) must be conditioned on the target's own classified modality**, computed per
  gene from its direct evidence, not inherited from an associated antigen — flagging this now so Step
  6's evaluation design accounts for it from the start.

### 3b. ChEMBL — bioactivity, with assay rigor and modality awareness (revised per C3)

- `src/fetchers/chembl.py`: resolve target via the UniProt accession from Step 1c. **Filter criteria,
  tightened, with confidence levels distinguished rather than collapsed**: `target_type = "SINGLE
  PROTEIN"`, human organism, assay type in `{B, F}` (binding/functional), no `data_validity_comment`.
  **Assay confidence 9** (direct single-protein assignment) is treated as direct evidence; **confidence
  8 permits homology-based target assignment** (the compound was tested against a homologous target,
  not necessarily this exact protein) and must be labeled separately (e.g. `"homology_assigned": true`)
  rather than presented with the same confidence as a 9. Preserve `assay_type`, `target_confidence`,
  organism, `standard_relation`, and compound ChEMBL ID for every retained record.
- **Correction to the planned test** (finding C3): pChEMBL values exist only for `relation = "="`
  records by ChEMBL's own convention, so a `chembl_min_pchembl` filter already structurally excludes
  `">"`/`"<"` records — a test asserting this is checking a guarantee of the data, not catching a bug;
  write the test to confirm this is understood (and doesn't regress if ChEMBL's convention is ever
  different for some assay type) rather than treating it as "the fix."
- **Explicitly do not let an empty/sparse ChEMBL section imply "undruggable"** — for antibody- or
  CAR-T-appropriate targets (see 3a), few or no small-molecule pChEMBL records is expected and
  uninformative, not evidence against the target. State this directly in the report section's copy.
- Label calculated properties **"physicochemical properties,"** not "ADMET" — reserve "ADMET" for actual
  ADMET-assay-derived evidence, which may be entirely absent.

### 3c. ClinicalTrials.gov — competitive landscape, with the target/antigen relationship modeled correctly

**Important biological correction, found by checking the actual gene and drug records**: the approved
drug dinutuximab beta (ChEMBL ID `CHEMBL5315068`, phase 4 for neuroblastoma) binds the **GD2
ganglioside antigen** (`CHEMBL3390823`) directly — `B4GALNT1` encodes an *enzyme* in GD2's biosynthetic
pathway, not the antigen itself. These are related but biologically distinct entities with different
intervention mechanisms (a small-molecule/antibody binds GD2; nothing in this pipeline's drug data binds
B4GALNT1 the enzyme). **This repo's own existing alias-generation prompt already gets this right** —
`src/gene_aliases.py:75` uses "GD2 synthase" for B4GALNT1, not "GD2" — so the fix is to carry that same
distinction through to the new trials/ChEMBL fetchers rather than accidentally widening it into a bare
alias relationship.

**Fix: model this as a typed relationship, not a synonym.** Add a small explicit `related_antigen:
{gene: str, antigen: str, antigen_chembl_id: str, relationship: "biosynthesizes"|"cleaves"|...,
supporting_source: str, mapping_version: str}` mapping (`src/gene_identity.py`, alongside the Step 1c
identity record) for the handful of genes in this pipeline's actual target panels where it applies
(B4GALNT1 → GD2, `CHEMBL3390823`, is the known/checked case; verify others case by case, don't assume
more exist). **Never add the antigen as a gene-symbol alias** in `src/gene_aliases.py`'s cache — that
cache feeds the PubMed query itself (`pubmed.py:65-81`), and conflating "GD2" into B4GALNT1's alias set
would attribute GD2-antigen literature directly to the B4GALNT1 gene record.
- **Two separate retrieval paths, not one toggled by a flag** — a gene's own ChEMBL/trials lookup
  (3b/3c above, requiring a resolved UniProt accession and `target_type = "SINGLE PROTEIN"`) **cannot
  retrieve a non-protein antigen like a ganglioside at all** — GD2 has no UniProt accession and fails
  that target-type filter structurally. Add a **separate related-antigen lookup**
  (`fetch_related_antigen_evidence(antigen_chembl_id)` in both `chembl.py` and `clinicaltrials.py`)
  keyed directly on the curated `antigen_chembl_id`/antigen name from the mapping above, with its own
  appropriate target-type handling (not `SINGLE PROTEIN`) — never routed through the gene's UniProt
  resolution at all.
- Store and render the antigen-matched results under an explicit **`"related_antigen_evidence"`** key,
  distinct from `"direct_target_evidence"` — never merged into one undifferentiated trial/drug list, and
  **explicitly excluded from direct-target potency counts and tractability scoring** (Step 3a/3b) — a
  gene with strong related-antigen drug evidence (B4GALNT1 via GD2) is not the same claim as "this gene
  itself has known drugs," and must not be scored as if it were.
- Dedupe across queries by NCT ID; **each distinct query has its own `total_count`** — label a
  phase/sponsor summary `"partial (top N of total_count)"` **per query**, not once globally, when
  `retrieved_count < total_count` for that query.

### New `PipelineConfig` fields (Step 3)

| Field | Default | Note |
|---|---|---|
| `enable_depmap` / `depmap_release` / `depmap_dependency_threshold` / `depmap_lineage_map` | **`false`** / pinned version / documented threshold / explicit disease→lineage config | |
| `enable_chembl` / `chembl_min_pchembl` / `chembl_min_assay_confidence` | **`false`** / `6.0` / `9` | |
| `enable_clinical_trials` / `clinical_trials_max_results` | **`false`** / `20` | |
| `enable_cbioportal` (Step 2) | **`false`** (was `true` in the earlier draft) | |

**Every new integration (cBioPortal, DepMap, ChEMBL, ClinicalTrials.gov) defaults to disabled on
initial rollout** — DepMap in particular triggers a large first-use download; none of these should be
on by default until a user has explicitly opted in after reviewing what each one does. Flip to `true`
defaults only once each has been validated in practice. All five need `webapp/schema.py` entries.

### Tests

- `tests/test_depmap.py` — load-once-with-lock behavior under simulated concurrent first-access; a
  checksum/integrity failure on download is handled, not silently ignored; modality-conditioning logic.
- `tests/test_chembl.py` — the target-type/confidence/validity filter; the pChEMBL/relation convention
  test (framed as documentation, per the correction above); an antibody-class gene's empty ChEMBL
  section renders without implying undruggability.
- `tests/test_clinicaltrials.py` — the B4GALNT1/GD2 case specifically: related-antigen trials are found
  AND stored under `"related_antigen_evidence"`, never merged into `"direct_target_evidence"`; per-query
  partial labeling.
- `tests/test_gene_aliases.py` — regression test that `related_antigen` mappings never leak into the
  gene-symbol alias cache that drives the PubMed query.

---

## Step 4 — Shared assembly consistency + the scoring-graph fix (revised per B7/B8)

### 4a. Explicit scoring-graph projection — fixing BOTH edges and nodes

`compute_priority_scores` (`network.py:205`) collapses the whole `MultiDiGraph` via `nx.Graph(G)` before
computing betweenness/degree, so any new edge type changes those terms even with no new weight. The
original fix (an edge-type allowlist) is **necessary but not sufficient** (finding B7): normalized
degree/betweenness also depend on the **total node count**, and satellite STRING-interactor nodes
already exist in the graph (`network.py:179-190`). Two more failure modes to fix at the same time:
- Using `G.edge_subgraph(...)` on the allowed edge types would **drop isolated target nodes entirely**,
  changing today's scores for genes with no qualifying edges.
- Using the full node set but a restricted edge set means any future node type added later for
  visualization only (a drug node, a trial node, a study node) would still shift every score, because
  the denominator (node count) moved.

**Fix:** `scoring_graph(G, edge_types, node_types={"target", "interactor"}) -> nx.Graph` — explicit
allowlists for *both* edges and nodes, keeping every node of an allowed type (including isolated
targets) while restricting edges to the allowed set. Default edge types = today's four
(`pathway_comembership`, `go_bp_comembership`, `direct_interaction`, `string_interaction`); new
genomic-alteration edges (if ever added — co-occurrence has a statistical-association meaning, not a
physical/functional one) stay excluded from the default unless explicitly reconfigured
(`network_centrality_edge_types`). Full graph (all edges/nodes) stays available for
visualization/Cytoscape export.

### 4b. batch_pipeline.py parity — correctly scoped, not "mechanical" (revised per B8)

The earlier plan's "fold the existing gap into one parity pass, it's mechanical" undersold the actual
work (finding B8): batch mode's single combined-text extraction (`batch_pipeline.py:63-81`) **discards**
the structured OpenTargets/UniProt payloads entirely and has no PubMed pathway-candidate selection step,
so there are no `literature_pathways` for `reconcile_pathways` to consume — parity isn't "call the same
attach functions," it requires restructuring batch mode's extraction itself to produce the same
structured intermediate shapes the live pipeline does. There's also a real **existing bug** worth fixing
in the same pass: batch mode's combined-text truncation (`batch_pipeline.py:78-81`) can cut the
UniProt/OpenTargets text sections entirely once ~20 PubMed abstracts fill the word budget, silently
starving those sources. Scope this as its own sub-effort with its own acceptance test (batch output
structurally matches live-mode output for a shared gene, not just "doesn't crash").

### Tests

- `tests/test_network.py` — `scoring_graph`'s node-count invariant (adding a non-scoring node type
  changes nothing); isolated-target preservation; the original edge-type-exclusion test.
- `tests/test_batch_pipeline.py` (new) — structural parity against live-mode output for a shared gene,
  explicitly defined (not "parity assertions" left vague); the truncation-starves-UniProt/OT bug fixed
  and regression-tested.

---

## Step 5 — Bounded multi-agent orchestration (revised per A2/B3)

### 5a. Specialists, with real dependencies and a baseline that is actually immune to policy (revised per A2)

`src/specialists.py`: `Specialist(name, run, depends_on: list[str], cheap: bool)`. Dependencies:
`LiteratureAgent`'s grounded pathway selection needs `UniProtAgent`/`OpenTargetsAgent`'s candidates
first; `ChemistryAgent` needs `UniProtAgent`'s resolved accession (via Step 1c); `ClinicalTrialsAgent`
needs alias-aware search terms (Step 3c), not `TractabilityAgent`'s `known_drugs` alone.

**The baseline/discretionary split needs to be stronger than "literature broadening is discretionary"**
(finding A2, which shows the original split didn't actually work): PubMed extraction output feeds
`disease_score` (weight 0.35), the overall `confidence` multiplier on the whole composite, the
confidence gate that decides whether PubMed's record even enters the merge, `interactors` (which become
`direct_interaction` edges and change centrality for OTHER genes too), and `literature_only` pathways
(which become co-membership edges, also affecting other genes' centrality). Treating "broaden the
literature search" as free discretionary depth is wrong — broadening changes every one of those. The
original baseline list also omitted STRING (feeds centrality) and CellxGene (weight 0.15) entirely.

**Corrected design:** the scored record for every ranked gene is built from a **fixed baseline defined
by the run's own configuration** — every source the run has enabled (UniProt, OpenTargets, GTEx safety,
Tractability/known-drugs, STRING, CellxGene **if `config.enable_cellxgene` is true for this run**, etc.)
at a fixed, non-discretionary depth, plus exactly **one deterministic PubMed pass at a fixed depth**
(today's default). Config-level enable/disable is orthogonal to, and takes precedence over, orchestrator
discretion — the orchestrator never decides whether an enabled baseline source runs; it only has
discretion over *investigation depth beyond* the baseline (5a below), and only for sources that are
on in the first place. Orchestrator discretion applies **only** to a separate,
**non-scoring-affecting** investigation layer: additional PubMed context, ChEMBL/trials/cBioPortal
*detail* for the report, none of which touches `disease_score`, `confidence`, the confidence gate,
`interactors`, or any pathway/edge the merged record exposes to `network.py`. Concretely: the
orchestrator's output is written to a **separate report-supplement record**, never merged back into the
fields `compute_priority_scores` reads. **Test this explicitly**: no discretionary action can change any
scored field, for any gene, under any orchestrator decision sequence — this is the test the original
design was missing and needed to hold up its own central claim.

### 5b. Orchestrator + cache (manifest lookup disambiguated — finding B2)

`src/orchestrator.py` — a bounded loop over the **non-scoring** investigation layer only (per 5a). A
single decision call (`decide_next_step`, via Step 0's structured-outputs pattern — it only ever produces a decision record, not a tool execution — no `temperature`)
proposes report-depth actions from a small enumerable set.

**Bounds, each independently enforced** (finding B3, several concrete holes closed):
- **Pass count**: `adaptive_max_passes` (default 2).
- **Wall-clock, with the actual overshoot risk fixed**: the Anthropic SDK's default request timeout
  (10 min) × its default retry count can overshoot a naive "N minutes per gene" budget by roughly 30
  minutes on a single call; set an explicit **per-call** timeout (via `client.with_options(timeout=...)`),
  not just a budget check between calls.
- **Cycle detection, strengthened**: "the same action proposed twice in a row" is defeated by an
  A→B→A pattern, or by parameter variants once more than 2 passes are allowed. Use a **finite enumerated
  set of (action, parameter) pairs**, each usable **at most once per gene**, rather than a same-action
  heuristic.
- **Run-level budget and hot-path cost**: add a run-level LLM-call/token budget across all genes, not
  just a per-gene one; the decision call must not sit on *every* gene's hot path regardless of whether
  anything needs investigating — add a cheap deterministic pre-check (e.g. "is confidence already above
  threshold and source_count ≥ 2") that skips the decision call entirely for the common case.
- **Concurrency**: `asyncio.Semaphore(config.semaphore_limit)` bounds concurrent *genes*
  (`pipeline.py:1145`), not concurrent LLM calls or NCBI requests — add a shared rate limiter for both,
  separate from the gene-level semaphore (ties to Step 1d's concurrency-limiter work).
- **Parameter threading, not config mutation**: `search_pmids`'s depth parameters are frozen at import
  time via `PipelineConfig` field defaults (`pubmed.py:86-87`) and `run_fetch_stage` doesn't pass
  overrides through (`pipeline.py:357`); `EXTRACTION_MAX_WORDS`'s truncation budget is similarly frozen
  at import (`extractor.py:30,241`). The orchestrator must pass broadening parameters **explicitly
  through the call chain**, never by mutating the shared `config` object — concurrent genes would race
  on a mutated singleton.
- **Factual correction to what "broadening" even does**: raising `pubmed_max_results` alone adds no
  additional abstracts to the extraction, because results are already sliced down to `limit`
  (`pubmed.py:122`) — the parameter that actually widens what gets extracted is
  `pubmed_extract_limit` (and, per the point above, `EXTRACTION_MAX_WORDS` must widen too, or the extra
  abstracts are fetched and then truncated away unused).
- **"No new evidence gained" detection, corrected**: comparing PMID sets (the original design) misses
  the most useful kind of broadening — raising the word budget so MORE of the SAME PMIDs' text is read.
  Compare a hash of the actually-rendered extraction request instead of the PMID set.
- **Malformed/contradictory decisions get their own outcomes, never "sufficient"**: an unparseable
  decision → outcome `decision_invalid` (stop investigating this pass, leave the baseline usable since
  it was never touched per 5a, but mark the investigation as **visibly incomplete**, not falsely
  "sufficient" — a human reviewing `loop_trace` needs to see the difference between "the orchestrator
  looked and found enough" and "the orchestrator's output was garbage and we gave up"). A decision with
  `sufficient: true` AND a non-empty `invoke` → outcome `decision_invalid` too (a contradictory decision
  is also malformed, not resolved by picking a side). Other terminal outcomes: `budget_exhausted`,
  `no_new_evidence`, `completed`.
- **Manifest cache, with downstream invalidation on replay** (corrected): the lookup key is {gene,
  config, orchestration-policy version, baseline-evidence snapshot hashes} → exactly one manifest. On
  replay, verify each recorded action's `result_snapshot_hash` in order; if one has changed, **that
  action is re-run live, AND every decision after it in the manifest is invalidated and re-decided from
  there** (not just the one action) — replaying later decisions against new upstream evidence can
  replay a "stop, sufficient" conclusion the new evidence no longer actually supports.
- **Run-level budget must be reserved atomically, not merely checked**: concurrent genes checking "is
  there budget left" and then spending it independently can all pass a stale check and collectively
  overspend. Reserve (decrement) the budget at dispatch time, before the call runs, including an
  allowance for the SDK's own retries — not after the fact.

### 5c. Rollout

`enable_adaptive_loop` defaults to `false`. Before flipping the default, compare against the fixed
pipeline and a simple rule-based baseline (no LLM judgment) on a handful of genes — earn the complexity.

### 5d. batch_pipeline.py

Orchestration's per-pass dependency on the previous pass's result doesn't fit one Batch submission, but
**successive batches is a real, not-ruled-out option** (submit pass 1 as a batch, decide, submit pass 2
as a batch) — v1 keeps batch mode's fixed single-pass behavior as a documented scope choice, not a
claimed architectural impossibility.

### Tests

- `tests/test_specialists.py` — dependency topological-sort correctness.
- `tests/test_orchestrator.py` — every bound independently enforced (pass count, per-call timeout,
  finite action/param-pair exhaustion, run-level budget reserved atomically at dispatch time, the
  deterministic pre-check skipping the hot path when evidence is already sufficient); the four distinct
  terminal outcomes (`decision_invalid`, `budget_exhausted`, `no_new_evidence`, `completed`) are each
  produced by their respective scenario, and `decision_invalid` is never confused with "sufficient" in
  `loop_trace`; **the 5a test that no discretionary action changes a scored field**;
  `enable_adaptive_loop=false` reproduces today's exact output.
- `tests/test_cache.py` — single-manifest-per-key lookup; a `result_snapshot_hash` mismatch triggers a
  live re-run of that action AND invalidates every decision recorded after it in the manifest, not just
  the one action.

---

## Step 6 — Versioned scoring experiments (revised per A3/C6)

**`scoring_profile` must NOT be part of the per-gene assembly cache key** (finding A3) — scores are
computed panel-wide, fresh, on every run (`pipeline.py:1208-1211`); the final cache stores only the
enriched *record*, not scores (`pipeline.py:1039`). Keying the assembly cache on profile would force an
LLM re-merge (`merger.py:422-439`) for every multi-source gene on every profile switch, and — combined
with Step 0's finding that no current model offers deterministic decoding any more — would conflate
formula differences with merge-call drift in exactly the comparison this step exists to make cleanly.
**Fix:** keep `scoring_profile` out of the per-gene key entirely; compute every profile's scores
side-by-side from the **same** `final_annotations.json`, as a pure post-hoc function over the already-
assembled records — a paired comparison, zero additional LLM cost.

**Evaluation design, corrected** (finding C6, which found the obvious version of this step would be
circular): a small hand-picked "known good targets" panel has no statistical power, and — because
`attach_tractability` always produces a non-empty dict today (per 1a) — a "known good" target already
tends to score well on tractability by construction, making a naive before/after comparison on such a
panel circular. **Fix:** include explicit **negative controls** (common-essential housekeeping genes,
expected to score poorly despite high DepMap essentiality — directly testing the C2/3a modality-
conditioning concern) alongside **surface-antigen-class positives** (expected to score well despite low
ChEMBL/small-molecule signal — also testing 3a/3b's modality awareness), and compare profiles on the
*same* paired records per the fix above, not on independently-run data. **Any new weighted term
(cBioPortal alteration frequency, DepMap essentiality) is promoted to a default profile only after this
comparison is documented, and DepMap's weight specifically must be modality-conditioned per Step 3a**,
never promoted as a flat term.

Preserve the existing composite as `baseline_v1` — **but note from Step 1a that "byte-identical" has a
precondition**: it only holds if the dead-code druggability fallback and the missing-GTEx-penalty
default were deliberately left unfixed in `baseline_v1` (decision deferred to Step 1a) and if the model
generation is held fixed (Step 0's migration is a separate axis from scoring-formula changes — don't
run both at once if the comparison needs to isolate one).

**"Byte-identical" is the wrong bar for anything touching a live LLM call — split the comparison into
four distinct axes instead of one blanket claim:**
1. **Exact scoring behavior on frozen annotations** — given a fixed, saved `final_annotations.json`
   (no LLM call involved), `compute_priority_scores` under `baseline_v1` must be byte-identical to
   today's output. This is the one place "byte-identical" is actually the right bar.
2. **A quality/sanity check for independent live extractions, not an equality assertion** — two
   independent live LLM calls can legitimately produce different-but-both-valid output now that no
   current model decodes deterministically (Step 0), so "compare two independently-run extractions for
   semantic equality" is the wrong test even with timestamps excluded. Instead check output *properties*:
   schema validity, confidence scores within an expected range, no hallucinated PMIDs, pathway selections
   actually grounded in the supplied candidates. Reserve genuine equality assertions for axes 1 and 3
   below, where inputs are frozen/mocked and determinism is actually expected.
3. **Orchestrator on/off, against the same frozen baseline artifacts** — don't compare two independent
   live runs (one orchestrated, one not); run the orchestrator against the *same* saved baseline inputs
   used in (1), so the only variable is orchestration, not independent model-call variance.
4. **Model quality, evaluated separately via a proper eval set** — not folded into the cache/orchestrator
   regression tests above; this is its own thing with its own held-out cases.

**Capture the golden fixtures for (1) and (3) before Step 0 lands, not before Step 1a** — Step 0's own
migration (dropping `temperature`, switching to structured outputs) already changes the LLM-driven
parts of the pipeline's output, so a "baseline" captured after Step 0 is already a different baseline
than today's production behavior; capture it first if today's exact behavior needs to be preserved as a
reference point at all.

**Controls alone don't validate a promotion — define the task, metric, and held-out set first.** Adding
negative/positive controls is a useful sanity check, but it doesn't by itself solve the stated
statistical-power problem, nor does passing it constitute "this scoring profile is better." Before
promoting any new weighted term, write down: what ranking task is actually being evaluated (e.g.
"ranks known validated targets above known non-targets for this disease context"), what metric measures
it (e.g. AUC, or rank correlation against an expert-curated ordering), and which cases are held out of
tuning entirely so the promotion decision isn't made on the same data used to pick the weights.

### Tests

- `tests/test_scoring_profiles.py` — the four comparison axes above, each as its own test category;
  `baseline_v1` matches today's formula on frozen annotations (axis 1, the only byte-identical claim);
  `experimental_v2` only reachable via explicit config; the negative-control/positive-control comparison
  runs against the defined metric and held-out set, not as a manual eyeball check.

---

## Step 7 — Conversational interface: read-only first, then a confirmed run-launcher

Unchanged in substance: CLI (`agent_cli.py`), `tool_choice: "auto"` (which, per Step 0, is now the
*only* viable option on current models anyway, not a deliberate exception). Read-only tools first
(`get_gene_annotation`, `list_runs`, `get_priority_ranking`, `explain_safety_flag`,
`search_cached_genes`); a separate, explicitly-confirmed `run_pipeline_for_genes` tool reusing
`webapp/runner.py`'s subprocess-spawn pattern. Webapp chat panel deferred.

### Tests

- `tests/test_agent_cli.py` — read-only tools against fixture run directories; confirmation required
  before `run_pipeline_for_genes` spawns.

---

## Step 8 — Autonomous target discovery (revised per B6/C5)

- `discover_targets_for_disease(disease_term, limit)` — disease-rooted `associatedTargets` query.
- **Candidate selection, made concrete (corrected twice now)**: top-K by OpenTargets' overall score
  (the first-revision fix) still doesn't remove the bias, because that overall score itself already
  aggregates literature-mining and known-drug evidence — moving the cutoff doesn't remove what's baked
  into the ranking variable. **Concrete fix:** pull candidates from **several specific evidence-data-type
  channels that OpenTargets exposes separately** (e.g. genetic association, somatic mutation, each
  scored independently of the aggregate), take the **union** of each channel's top candidates, dedupe,
  and **keep which channel(s) surfaced each candidate** as part of its record — this is concrete enough
  to implement consistently, unlike "top-K and/or data types."
- **No hard literature-triage filter on INCLUSION**: record `{"literature_support": bool, "reason":
  str}` as metadata per candidate, never as a gate at the discovery stage. **But a second, previously
  unaddressed exclusion gate exists further downstream**: `run_gene` already returns `None` for any gene
  where every source extraction fails the 0.65 confidence gate (`pipeline.py:995`-ish) — exactly the
  outcome a novel, sparsely-published discovered candidate is likely to hit, and today that gene simply
  vanishes from `final_annotations.json` with no trace. **Fix: define and preserve an explicit terminal
  status for every discovered candidate** — `ranked` (made it into the scored output), `insufficient_
  evidence` (failed the confidence gate), `unresolved_identity` (Step 1c's identity resolution failed),
  or `processing_failure` (a fetch/extract error) — and record all four, with reasons, in
  `discovery_candidates.jsonl`, rather than letting three of those four outcomes look identical to "never
  discovered at all."
- **Simplify the subprocess-boundary design — the original "own subprocess" framing overcorrected**:
  the actual problem was specifically running discovery **inside the webapp server process**, where
  `load_disease_context()` would read the server's own environment instead of the submitted form's
  override. Running discovery as the **first step inside `pipeline.py`'s own `main()`, in the
  already-spawned child process** (which already has the correct submitted env and is already under the
  webapp's existing process-group cancel mechanism; for CLI users it's simply "the first thing
  `pipeline.py` does") is simpler than inventing a third subprocess lifecycle.
- **Progress contract, corrected — a count alone can't populate `RunState.genes`**: a bare `DISCOVERY
  status=done genes=N` line gives the runner a number, not the gene identities it needs to initialize
  per-gene status tracking (`RunState.genes` drives the displayed gene list, not just `total`). **Fix:**
  discovery **atomically writes the generated gene-list file into the run directory first** (same file
  format/location the hand-entered path already uses), **then** emits a simple completion line
  (`DISCOVERY status=done`); `webapp/runner.py` reads that known file path once it sees the completion
  line and initializes `RunState.genes`/`total` from its actual contents — no new count-bearing
  protocol needed.
- **Named edge cases**: empty discovery (zero candidates found — the pipeline proceeds with an empty
  gene list and the report says so explicitly, rather than erroring confusingly later); cancellation
  during discovery (same process-group kill as today, just happening before the gene list exists yet —
  the UI shows a "cancelled during discovery" state distinct from "cancelled during annotation");
  cancellation during annotation (unchanged from today).
- **Use `discovery_candidates.jsonl` for the incremental log, not `.json`** — appending one JSON object
  per line produces JSONL, not a valid single JSON document; using a `.json` extension for that shape
  was a mistake in the earlier draft. Mirror `pipeline.py`'s own existing pattern exactly
  (`annotations.jsonl` appended per-gene during the run; `final_annotations.json` written once, whole,
  at the end): write the **full initial candidate inventory** (every candidate, status `pending`) to
  `discovery_candidates.jsonl` before processing any of them, then append a status-update line per
  candidate as its terminal status becomes known — so an interrupted run preserves both the
  already-resolved candidates AND the still-`pending` ones, rather than losing track of what was
  discovered at all. Optionally emit a consolidated `discovery_candidates.json` snapshot at the end for
  convenience, generated from the `.jsonl` log, same relationship as the existing
  `annotations.jsonl`/`final_annotations.json` pair.

### Tests

- `tests/test_discovery.py` — multi-channel union-and-dedupe selection is actually used (not a single
  aggregate-score cutoff); literature-triage metadata is attached, never filters at discovery time; all
  four terminal statuses (`ranked`/`insufficient_evidence`/`unresolved_identity`/`processing_failure`)
  are reachable and recorded with reasons; the generated gene-list file format matches
  `inputs/target_genes.txt` parsing; discovery running inside `pipeline.py`'s own process reads the
  correct submitted env when spawned from the webapp.
- `tests/test_webapp.py` — the runner reads the atomically-written gene-list file after the `DISCOVERY
  status=done` line and initializes `RunState.genes`/`total` from its actual contents; empty-discovery,
  cancel-during-discovery, and cancel-during-annotation each produce the correct distinct UI state;
  conditional gene-list requirement when discovery is enabled.
- `tests/test_discovery.py` — `discovery_candidates.jsonl` starts with every candidate at `pending`
  before processing, and a simulated interruption after N of M candidates leaves those N updated plus
  the rest still visibly `pending`, not missing.

---

## Cross-step notes

- **Model-generation migration (Step 0) and scoring-formula changes (Step 6) are separate axes** — never
  run a comparison that changes both at once; hold one fixed while varying the other.
- **Cache-record `schema_version` is separate from `EXTRACT_PROMPT_VERSION`-style prompt versioning**
  (finding F) — don't conflate a cache *shape* version with a prompt/extraction *content* version in the
  cross-step notes or in code; they invalidate independently.
- **A `weights: dict[str, float]` representation (mentioned in Step 6 as a future option) has two real
  costs if adopted** (finding F): it breaks `webapp/static/app.js`'s live weight-sum-equals-1.0 check
  (`app.js:113-116`, which expects named fields), and existing `WEIGHT_*` env vars would be silently
  ignored rather than erroring — if this representation is ever adopted, both of those need an explicit
  migration, not an assumption it's a drop-in.
- **The per-study edge-key collision fix (originally flagged for the co-occurrence edge type) doesn't
  apply in v1** — v1 uses exactly one configured study (`cbioportal_study`, singular), so there's no
  multi-study collision to fix yet; removed from scope, noted here so it isn't silently forgotten if
  multi-study support is ever added later.
- **The model-selection table is missing no roles now** — `disease_term_model`, `census_tissue_model`,
  and `synonym_model` (existing config fields that also call into `call_tool`/their own client) need the
  same Step 0 migration as extraction/merge; don't treat Step 0 as scoped to just the two main roles.
- **The cost-estimate formula in `RunStats.estimated_cost_usd` is hardcoded to Sonnet 4.6 pricing**
  (`pipeline.py:224-232`) — update it as part of Step 0's model migration, or cost reporting silently
  becomes wrong the moment the model default changes.
- **No new envelope-consumer audit gets skipped**: the `{"status": ..., "data": ...}` wrapper (Step 1a)
  changes the shape every existing consumer of `merged["tractability"]`/`merged["cbioportal"]`/etc.
  expects — explicitly audit and update `network.py:262-268` (the `if tractability` truthiness check,
  which must check `status`, not just dict-non-emptiness), the report renderers
  (`generate_report.py:336,375` and the new Step 2/3 ones), and the Cytoscape export, as part of Step 1a
  itself, not as an afterthought discovered later.
- **Capture golden score fixtures before Step 0 lands, not just before Step 1** — Step 0's own migration
  (dropping `temperature`, switching to structured outputs) already changes LLM-driven output, and Step
  1a's envelope change plus its missing-data-policy decisions touch `compute_priority_scores` directly;
  a snapshot of today's exact output taken before *either* lands is the only reliable reference point
  for what Step 6's frozen-annotation comparison (axis 1) is actually being compared against.
- **MCP tools vs. pipeline fetchers** — the `mcp__plugin_bio-research_*` tools connected to this chat are
  for interactive research only; `pipeline.py` runs as an independent subprocess and its fetchers must
  call public REST APIs directly via `httpx`.
- **No Windows work** — every new fetcher is pure HTTP; the orchestrator and CLI are naturally OS-agnostic.

---

## Critical files

- `pipeline.py` — stage sequence, cache-key functions, `run_gene`, `prune_stale_cache`, `RunStats.estimated_cost_usd`
- `src/llm.py` — `call_tool` (Step 0's migration and Step 1d's async fix both land here)
- `src/config.py` — `PipelineConfig`, weight-sum validation
- `webapp/schema.py` / `tests/test_webapp.py` — hard form-parity contract for every new field
- `webapp/runner.py` — `RunState`/`total`, env-override mechanism, subprocess-spawn pattern (discovery + CLI reuse this)
- `src/network.py` — `build_target_network`, `compute_priority_scores`, the `scoring_graph` fix (edges AND nodes)
- `src/tractability.py` — the structural-attach pattern to mirror, now extended with the Step 1a status contract
- `src/fetchers/string_db.py`, `src/fetchers/pubmed.py`, `src/fetchers/opentargets.py`, `src/fetchers/uniprot.py` — fetcher conventions and the gene-identity inconsistencies (1c) to fix
- `src/filters/gtex_safety.py` — the download/cache pattern to adapt (not copy verbatim) for DepMap
- `src/fetchers/cellxgene.py` — its under-versioned side cache, folded into Step 1b's parity fix
- `batch_pipeline.py` — Step 4b's real (not mechanical) parity scope

## Verification

- `pytest -q` after each step; all existing tests plus the new ones per step must pass.
- Step 0: first, check and record the currently-installed `anthropic` SDK/API-version combination
  (don't assume the current deployment is already broken). Then a smoke-test run against each target
  model (`claude-sonnet-4-6` unchanged; `claude-haiku-5-5` and `claude-sonnet-5-5` under the migrated
  structured-outputs pattern for extraction/merge) across a representative sample of real genes — large
  enough to measure an actual refusal rate, not just confirm the happy path — confirming no
  `BadRequestError`, correct `refusal`-status handling, and a measured (not assumed) refusal rate.
- Step 1: golden fixtures captured before Step 0 lands (per the cross-step note above); a config change to one source's params
  leaves other sources' cached snapshots untouched; the GTEx-download-failure case is never cached as a
  permanent no-penalty result.
- Step 2: a gene with `not_profiled` status renders distinctly from `observed_zero`, never collapsed; a
  co-occurrence pair's FDR-corrected significance differs visibly from its raw p-value in at least one
  test fixture.
- Step 4: adding a co-occurrence edge between two genes does not change a third, unrelated gene's
  betweenness/degree; adding a new non-scoring node type doesn't either.
- Step 5: `ENABLE_ADAPTIVE_LOOP=false` output is byte-identical against the same frozen baseline
  artifacts used for Step 6's axis-3 comparison (not an independent fresh run); a `true` run's
  `loop_trace` is reviewable and demonstrates that no scored field differs from what the fixed baseline
  (no orchestrator) would have produced for the same gene, for a case where the orchestrator chose to
  investigate further.
- Step 6: the negative-control/positive-control comparison actually runs and produces a documented
  before/after, not a manual eyeball check.
- Step 8: a discovery run's candidate list is the deduplicated union across the specified
  evidence-data-type channels (verify multiple channels actually contribute, not one aggregate-score
  cutoff); a candidate with weak literature support appears in the output with that metadata attached,
  not absent; a candidate that fails the downstream confidence gate still appears in
  `discovery_candidates.jsonl` with status `insufficient_evidence`, not silently missing.

# Phase 4 design note: claim-level provenance

_2026-12-07. Design only: nothing here is implemented. Written against `main` @ `1201cd3` plus
the uncommitted Phase 3A close-out. Evidence for every number below:
`docs/experiments/2026-12-phase4-design/`. Those probes are offline, with no model call and
no `.env`._

**Recommendation:** option B, an additive, independently versioned, report-only claim layer.
Build it in two steps:
- **B-det** (deterministic, $0)
- **B-model** (attribution of the remaining claims, about $0.40–0.70 for the pilot, approved
  separately)

Phase 4-INJ, which hardens the extraction and merge prompts, is a separate, separately
approved step (§6).

**Status (2026-12-07):**
- Option B is approved.
- **B-det is implemented as Phase 4A.** Code: `src/claims.py`. Results:
  `docs/experiments/2026-12-phase4a/results.md`.
- B-model (4B) and Phase 4-INJ each still need their own approval.

---

## 1. The contracts as they are (inspected, not assumed)

| Contract | What the code does | Consequence for claims |
|---|---|---|
| Extraction (`src/extractor.py:extract_from_text`) | One call per source and gene. PubMed: `pipeline.pubmed_text` renders the abstracts that fit `EXTRACTION_MAX_WORDS` as `PMID:x\n<abstract>`, sorted by PMID. Titles are **not** sent. UniProt and OpenTargets: a formatted text block, with `disease_focus=False`. | The model sees one block of up to 20 abstracts. No item it returns names the PMID it came from. |
| Grounded pathways | PubMed pathways are selected from Reactome/GO candidates, each with a verbatim `supporting_evidence` quote. | Pathways are the only claims with a quote today. |
| `source_pmids` | Attached **after** the call (`annotation["source_pmids"] = validate_pmids(...)`): every fetched PMID, whether or not its abstract fit the budget. | It is a per-record list, not per-claim attribution. It can include PMIDs the model never saw. |
| Extract cache (`outputs/cache/extract/<gene>_<hash>.json`) | Stores `{label, llm_request_hash, llm_result_hash, result, usage}`. The label is `extract_from_text(<gene>)` for **all three** sources. `result` has **no** `source_pmids`. | **The brief's premise does not hold.** These records carry neither their source nor their PMIDs. The source *can* be recovered deterministically (§3). |
| Merge (`src/merger.py:merge_annotations`) | The gated per-source records go in as one anonymous JSON list, with no source label. Out comes one `annotate_target` record. `source_pmids` is the union, and the post-processing is deterministic. | The merge can reword, combine or (rarely) introduce items. Its output carries no per-item origin. |
| Assembly (`pipeline.assemble`, `src/merger.py:reconcile_pathways`) | Pathways are sorted into five provenance tiers, matched on Reactome/GO **ID**. `pathway_details` keeps name, ID, provenance and quote. | Pathway claims already have source IDs. Only the quote's PMID is missing. |
| Evidence statuses (`src/evidence.py`) | `envelope(status, data, reason)`. Report-only namespaces (`REPORT_STATUS_NAMESPACES`) keep their statuses out of `evidence_status`. | A claim layer reports its statuses inside its own namespace, as `surface_evidence` does. |
| Scored fields (`src/orchestrator.py:SCORED_FIELDS`) | `pathways`, `pathway_details`, `disease_associations`, `interactors`, `druggability_notes`, `tractability`, `confidence`, `source_count`, `string_interactors`, `safety_assessment`, `cellxgene_expression`, `evidence_status` | A claim layer reads these and never writes them. |
| Cache keys | Extract and merge keys are `llm_request_hash` (`{model, system, messages, schema, max_tokens[, effort]}`). Source keys come from `config_slice`. The decision key is `orchestrator.manifest_key`. | Anything that leaves prompts, schemas and scored fields alone leaves these keys alone. |
| Untrusted text (`src/untrusted.py`) | `with_untrusted_clause()` and `wrap_source(id, text)`. Extraction and merge are still `PENDING_EXTRACTION_STEP`. | A new claim prompt must use both from the start (invariant 7). |

**Pilot data** (the latest RMS run, `20261206_live_s55_gate045`: CD276, FGFR4, GPC3, MYOD1,
SIX1; and the latest NBL run, `20261207_phase1_C`: MYCN, CD276, GPC2, B4GALNT1):
- 9 genes, 27 cached extractions and 7 merges.
- Measured spend for producing them: **$0.606** at the recorded models (a mix of Sonnet 4.6
  and 5.5).
- PubMed extraction is 56% of that: about $0.038 per gene.

## 2. Is the source text available? (no refetch)

All of it is. Every source snapshot behind the 9 pilot genes is in `outputs/cache/sources/`:
identity, PubMed, UniProt, OpenTargets, STRING, CellxGene, cBioPortal, DepMap, ChEMBL and
ClinicalTrials.gov, 9/9 each. Each run's `raw/<gene>_raw.json` also holds a copy, and
`refs/gtex_median_tpm.gct.gz` is present.

**What is missing or limited:**
1. **Titles were not shown to the extractor.** They are in the snapshot. They may be cited,
   but must be flagged `seen_by_extractor: false`.
2. **Empty abstracts:** MYCN 2, FGFR4 1, MYOD1 1. These PMIDs are cited in `source_pmids`
   and have no text, so no claim can be attributed to them.
3. **A cited PMID with no record:** SIX1 cites 20 PMIDs but has 19 abstract records. The
   20th was never shown and is a citation without evidence. That is a pre-existing finding
   for the Phase 5a "invalid or missing PMIDs" check.
4. **No full text.** Assay and experimental system are often not stated in an abstract.
5. **No GO evidence codes.** The UniProt snapshot keeps `{id, aspect, term}` without
   ECO/evidence codes, so a GO-derived claim cannot be classed as experimental or inferred
   without a refetch. That needs a separate approval.
6. **No OpenTargets evidence types.** Disease associations carry `{name, id, score}` only,
   with no datatype breakdown (genetic, somatic, literature, animal model).
7. **The adaptive loop's extra evidence** (`report_supplement`) is outside the pilot scope.

## 3. What can be done deterministically (measured on the 9 pilot genes)

| Step | Result | How |
|---|---|---|
| Map each cached extraction to its source | **27 / 27** (PubMed, UniProt, OpenTargets for each gene). Nothing unmapped. | Re-render each source's request from the cached snapshots and the run's recorded config (`run_config.json`, now allowlisted), using the existing `RequestRecorder`, and match `llm_request_hash`. No model call. The mapping must be **stored** in the claim layer when built: a later prompt change (Phase 4-INJ) changes what the current code renders. |
| Trace a merged claim to the extraction(s) that contain it (exact, normalized text) | functions **60/69**, cellular states **88/88**, disease associations **67/68**, interactors **49/49**, druggability notes **6/9** | String equality after normalization. The 13 misses are merge rewording, which goes to the model step or is marked `merge_only`. |
| Pathway quote → PMID | **30/32** quotes occur verbatim in exactly one or more shown abstracts (29 in exactly one) | Substring match on normalized text. |
| Pathway → structured ID | all 167 `pathway_details` entries: 57 OpenTargets/Reactome, 110 GO | Already assembled (ID-matched tiers). No literature-only pathway exists in the pilot. |
| PubMed-origin claim phrase in an abstract | disease 52/54, interactors 23/27, cellular states 16/62, functions 3/29, druggability 0/6 | Verbatim phrase match. That gives a **candidate** PMID: the phrase occurs there, which is not proof of support. Functions and cellular states are paraphrased, so they need the model step. |
| Structured-source claims | UniProt (accession, GO ID), OpenTargets (Ensembl, Reactome, EFO/MONDO disease ID), CellxGene prefix `CellxGene: ` | The ID comes from the snapshot the extraction rendered. The excerpt is the rendered line. |
| Disease context | per candidate source | Deterministic: does the excerpt (or abstract) contain a `DISEASE_TERMS` / query term of the run's disease? This gives disease-specific vs pan-disease, recorded as a fact about the text, not a verdict. |
| Evidence type | deterministic for structured sources (GTEx/CellxGene → RNA, HPA → protein, GO → functional annotation, OpenTargets association → association score) | For literature it is unknown deterministically. The model step may propose `assay` / `evidence_type` from the excerpt, as an attribute, never a verdict. |

## 4. The three options

### Option A: replace the primary annotation schema with claims
- **Files and schema:**
  - `src/extractor.py`: `ANNOTATION_TOOL` items become claim objects with PMIDs and
    excerpts.
  - `src/merger.py`: prompt and schema carry citations through the merge.
  - Every reader of the scored fields: `src/network.py`, `src/scoring.py`, `pipeline.py`,
    `batch_pipeline.py`, `scripts/generate_report.py`, `scripts/report_sections.py`,
    `src/agent_tools.py`, `src/orchestrator.py`.
  - `tests/fixtures/baseline_v1`.
  - Shape changes in `disease_associations`, `interactors` and `druggability_notes`, which
    are scored fields.
- **Cache and migration:**
  - `EXTRACT_PROMPT_VERSION` bump.
  - Every extract, merge and final entry invalid for every gene.
  - Historical runs need adapters, or readers break.
  - `baseline_v1` byte-identity can only be kept by an adapter that projects claims back to
    the old shape.
- **Scientific limits:**
  - Re-extraction re-rolls every annotation (no temperature control), so rankings move for
    reasons unrelated to provenance.
  - Attribution is self-reported by the same call that makes the claim.
- **Model cost:**
  - Pilot: re-extract and merge 9 genes with roughly twice the output, **about $1.0–1.3**.
  - Then every other cached gene on its next run.
- **Tests and acceptance:**
  - The full baseline regression through an adapter.
  - Readers handle both shapes.
  - Every cited ID validated.
  - Ranking changes explained gene by gene.
- **Verdict:** highest risk. It breaks invariant 2 (frozen baseline) in spirit even with an
  adapter. Not recommended.

### Option C: versioned optional claim fields inside `ANNOTATION_TOOL`
- **Files and schema:**
  - `src/extractor.py`: an optional `claims[]` (claim text, PMIDs, quote) beside the
    existing fields.
  - `src/merger.py`: citations carried through, with the prompt and schema extended.
  - `pipeline.py`: validation of the cited IDs.
  - Report and MCP readers.
  - The existing fields keep their shape.
- **Cache and migration:**
  - The prompt and schema change, so every extract and merge hash changes and
    `EXTRACT_PROMPT_VERSION` is bumped.
  - Re-extraction is required. Scored *values* change for re-extracted genes, though the
    scoring code does not.
  - Old runs simply lack `claims`.
- **Scientific limits:**
  - Same self-attribution issue as A.
  - Merge-stage rewording can orphan citations unless the merge is made citation-aware.
  - The re-roll of the primary annotation is unavoidable.
- **Model cost:**
  - Pilot **about $1.0–1.3**, with the untrusted-text hardening riding on the same
    re-extraction.
- **Tests and acceptance:**
  - Old records still read.
  - `baseline_v1` fixtures unchanged.
  - Every claim ID validated.
  - Disagreement between `claims` and the primary fields is reported.
  - Ranking changes for re-extracted genes listed and explained.

### Option B: additive, report-only claim layer (recommended)
Detailed in §5.
- **Files and schema:**
  - `src/claims.py` (new): decompose, deterministic attribution, model attribution and
    validation.
  - `pipeline.py`: a `run_claim_stage` at report time, after final assembly, as for surface
    evidence.
  - `src/cache/fields.py` and `src/cache/layers.py`: a new `claims` layer.
  - `src/config.py` plus `webapp/schema.py`: `enable_claim_provenance` (default off) and
    `claim_model`, both declared, with the parity tests.
  - `src/evidence.py`: `REPORT_STATUS_NAMESPACES` gains `claim_provenance`.
  - `scripts/report_sections.py` (render) and `src/agent_tools.py` (`RECORD_FIELDS`, so MCP
    serves it read-only).
  - Tests.
  - **No existing field changes.**
- **Cache and migration:**
  - A new `outputs/cache/claims/` layer.
  - Key: `stable_hash` of `{CLAIM_LAYER_VERSION, claim_model, the content hash of the
    claim-bearing record fields, extraction llm_result_hashes, source snapshot
    source_content_hashes, disease context}`.
  - Extract, merge, final, source and decision keys are untouched.
  - Old runs have no `claim_provenance`. It can be built afterwards from their caches,
    because §2 shows nothing needs refetching.
- **Scientific limits:**
  - **Attribution only:** it says where a claim *appears to come from*, not whether the
    source supports it. That is the Phase 5 critic's job.
  - Abstract-only text.
  - Merge rewording leaves some claims `merge_only`.
  - Phrase matches are candidates, not support.
  - No GO evidence codes or OpenTargets datatypes (§2).
- **Model cost:**
  - **B-det:** $0.
  - **B-model:** one call per gene, only over the claims B-det left without a PMID. Input
    about 12k tokens of abstracts, 2k of structured excerpts and 1.5k of claims; output
    about 1–2k tokens.
    - Sonnet 4.6: about $0.06–0.08 per gene, **about $0.50–0.70 for the 9-gene pilot**.
    - Sonnet 5.5: about $0.04–0.05 per gene, **about $0.40–0.45**.
  - Hard per-run call cap; approved before running.
- **Tests and acceptance:** §5.5.

## 5. Option B in detail

### 5.1 Claim decomposition (of the actual merged record, never a new annotation)
One claim per item of the LLM-derived fields, in the record as stored:

| Field | Claim | `field_path` example |
|---|---|---|
| `functions` | each item | `functions[2]` |
| `cellular_states` | each item. `CellxGene: x` items are claims with a CellxGene source, made deterministically | `cellular_states[7]` |
| `disease_associations` | each `{disease, role}`; `evidence_strength` kept as an attribute | `disease_associations[0]` |
| `interactors` | each symbol | `interactors[4]` |
| `druggability_notes` | each sentence (deterministic split) | `druggability_notes#s1` |
| `pathway_details` | each entry (name, ID, tier, quote) | `pathway_details[12]` |

Structured fields (`tractability`, `known_drugs`, `string_interactors`, `safety_assessment`)
are sourced by construction and are not decomposed in the pilot.
- **Invariant:** the number of claims equals the number of decomposable items. None is
  dropped, merged away or rewritten.
- **Invariant:** the claim's `text` equals the value at `field_path`.

### 5.2 Stable claim ID
`claim_id = "cl_" + stable_hash({"gene", "field", "assertion"}, 16)`, where `assertion` is:
- the normalized text (lower-case, non-alphanumerics collapsed)
- for disease associations: `disease|role`
- for pathways: the Reactome/GO ID when present, else the normalized name

**Consequences:**
- The ID is independent of position, run, model and timestamp.
- A rerun that reproduces an assertion reproduces its ID, so Phase 5b labels carry over.
- A reworded assertion gets a new ID; the label carry-over rate is reported.
- Duplicates within a field collapse to one claim with the union of `field_path`s and
  candidate sources.

### 5.3 Claim record
```json
{"claim_id": "cl_…", "gene": "GPC2", "field": "disease_associations",
 "field_paths": ["disease_associations[0]"], "text": "neuroblastoma",
 "attributes": {"role": "therapeutic_target", "evidence_strength": "strong"},
 "origin": {"extractions": ["pubmed"], "method": "exact_item_match"},
 "candidate_sources": [
   {"source": "pubmed", "source_id": "PMID:12345678", "excerpt": "…verbatim…",
    "excerpt_verified": true, "seen_by_extractor": true, "method": "phrase_match",
    "evidence_kind": "literature", "evidence_type": null, "assay": null,
    "disease_context": "neuroblastoma", "disease_specific": true}],
 "attribution_status": "attributed",
 "verification": null}
```
- **`method`** is one of `quote_match`, `phrase_match`, `structured_id`, `cellxgene_prefix`
  or `model`.
- **`attribution_status`** is one of:
  - `attributed`
  - `origin_only`: the extraction is known, but no specific source ID
  - `merge_only`: no extraction holds it verbatim
  - `no_source_text`: every candidate source is empty
  - `unattributed`
- **Unattributed claims are kept,** with their status.
- **`verification`** stays `null`, reserved for the Phase 5 critic.

The layer envelope records:
- `claim_layer_version`, `claim_model` and the key inputs;
- the stored source↔extraction hash map;
- usage and cost of any model call;
- per-source statuses inside the namespace.

### 5.4 Validation and untrusted-source mitigation (from the start)
- **ID validation:** every `source_id` must be in the gene's retrieved evidence:
  - PMIDs whose abstracts were in the shown text (titles allowed with
    `seen_by_extractor: false`)
  - the UniProt accession and GO IDs in the snapshot
  - the Ensembl, Reactome and disease IDs in the OpenTargets snapshot

  Anything else is **rejected and logged, never repaired**.
- **Excerpts:** an excerpt must be a verbatim substring of the named source's text, after
  whitespace normalization. Otherwise `excerpt_verified: false` and the citation is dropped.
  The claim stays.
- **B-model prompt:**
  - `with_untrusted_clause()`; every abstract and structured excerpt is wrapped with
    `wrap_source("PMID:x" | "UniProt:…", text)`.
  - Closed structured-output schema: `claim_id` and `source_id` are **enums** of the IDs
    supplied.
  - No verdict field. No free-text field reaches the record unvalidated.
  - The model can only point at supplied passages; code checks each pointer.
- **Isolation:** the layer has no write path to any existing field. A test asserts that
  `SCORED_FIELDS`, the extract/merge/final cache entries and the decision keys are unchanged
  with the layer on.

### 5.5 Tests and acceptance (offline unless marked)
- **Scoring isolation:**
  - `baseline_v1` scores byte-identical with the layer on and off.
  - Pilot `prioritized_targets.tsv` byte-identical.
  - The `SCORED_FIELDS` content hash unchanged.
- **Other caches untouched:**
  - No write to `extract/`, `merge/`, `final/` or `sources/`.
  - `manifest_key`, `render_state` and the action menu unchanged.
- **Decomposition:**
  - Claim count equals the decomposable item count.
  - Each `field_path` resolves to the claim text.
  - Unattributed claims present.
- **ID stability:**
  - Same input twice → identical layer.
  - Shuffled item order → same IDs.
  - Editing one item changes one ID.
  - A label file keyed by `claim_id` survives a cache replay.
- **ID validation:**
  - A planted foreign PMID, a PMID from another gene, a PMID with an empty abstract and an
    invented GO ID are each rejected.
  - Excerpt not verbatim → citation dropped, claim kept.
- **B-det seal:** zero model calls under a socket, model and `.env` seal.
- **B-model** (mocked): a model that obeys a planted instruction in an abstract still
  cannot:
  - cite an ID outside the enum
  - add a field
  - emit a verdict
  - reach a scored field
- **Replay:** the second build makes 0 calls and is byte-identical.
- **Off switch:** disabled → no fetch, no call, records unchanged.
- **Pilot acceptance (B-det, $0):**
  - All the invariants above hold.
  - Attribution coverage reported per field and per gene, honestly. There is no coverage
    target, because the goal is an accurate account, not a high number.
  - You review a sample of attributions.
- **Pilot acceptance (B-model, paid, approved budget):**
  - Same invariants.
  - Spend within the cap.
  - Every model-proposed citation validated or rejected and counted.
  - Before/after coverage per field.

## 6. Extraction and merge prompt hardening (Phase 4-INJ)

**Why it is needed:**
- Invariant 7 is still "partially met": `PENDING_EXTRACTION_STEP = {src/extractor.py,
  src/merger.py}`.
- The extractor reads retrieved abstracts unwrapped.
- The merger reads records derived from them, again unwrapped and without source labels.

Under B this is its own step, independent of the claim layer:
- **Extraction:** `with_untrusted_clause()` on both system prompts. Each abstract wrapped as
  `wrap_source("PMID:x", abstract)`. The UniProt and OpenTargets blocks wrapped with their
  accession or Ensembl ID.
- **Merge:** the same clause. Each per-source record wrapped and **labelled with its source**
  (`wrap_source("extraction:pubmed", json)`). This also gives the merge the origin it lacks
  today.
- **Version:** `EXTRACT_PROMPT_VERSION` `"14"` → `"15"`. `PENDING_EXTRACTION_STEP` becomes
  empty.
- **Cache effect:**
  - Every extract and merge request hash changes, for every gene.
  - Re-extraction re-rolls the primary annotations, so scored values and rankings can move.
  - `baseline_v1` fixture tests are unaffected (frozen records).
- **Interaction with B:**
  - The claim layer is keyed to the extraction result hashes and record content, so it
    rebuilds automatically after INJ.
  - Claim IDs survive wherever an assertion is reproduced.
  - The stored source↔extraction map keeps pre-INJ layers interpretable.
- **Cost for the pilot:**
  - Re-extract 27 calls and re-merge up to 9: about 179k input and 21k output tokens by the
    measured usage.
  - About **$0.85 at Sonnet 4.6 list prices**, less with prompt caching, about $0.60 on
    Sonnet 5.5.
  - Approved separately.
- **Tests and acceptance:**
  - `test_every_llm_call_site_is_hardened_or_explicitly_pending` with an empty pending set.
  - A planted-instruction abstract through the real extractor prompt, with a mocked model,
    yields no off-schema output.
  - Ranking changes for the re-extracted pilot genes listed and explained.
- **Recommended order:**
  1. B-det
  2. B-model
  3. INJ

  This way the claim layer is first measured on the annotations that exist today.

## 7. Pilot scope and costs (all need approval before running)

| Step | Genes | Model calls | Cost |
|---|---|---|---|
| B-det | RMS (CD276, FGFR4, GPC3, MYOD1, SIX1) + NBL (MYCN, CD276, GPC2, B4GALNT1) | 0 | $0 |
| B-model | same 9 | ≤ 9 (one per gene, residual claims only) | about $0.40–0.70 |
| Phase 4-INJ | same 9 | ≤ 36 (27 extraction + ≤ 9 merge) | about $0.60–0.85 |

## 8. Decisions needed from you

1. **Option:** A, B or C (recommended: B).
2. **If B:** approve B-det as offline implementation work. B-model and Phase 4-INJ each need
   their own approval and budget later.
3. **Pilot runs:** confirm `20261206_live_s55_gate045` (RMS) and `20261207_phase1_C` (NBL).
4. **Scope:** whether the pilot should also decompose `report_supplement` (adaptive-loop)
   evidence. Recommended: no, not in the pilot.

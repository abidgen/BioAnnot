# Phase 4A — deterministic claim provenance (B-det), offline results

Date: 2026-12-07.

Runs:
- RMS `20261206_live_s55_gate045` (CD276, FGFR4, GPC3, MYOD1, SIX1).
- NBL `20261207_phase1_C` (MYCN, CD276, GPC2, B4GALNT1).

Reproduce from the repo root, in the `bio_annot` env:

```
PYTHONDONTWRITEBYTECODE=1 python docs/experiments/2026-12-phase4a/run_phase4a.py
```

The run is offline and costs **$0**:
- model calls are blocked;
- sockets are blocked;
- `load_dotenv` is neutralized, so `.env` is never read.

Each worker gets only its run's recorded `run_config.json` settings. Run files are copied into a temporary workspace. The `outputs/` tree (781 files, size and mtime) is fingerprinted before and after the run: **unchanged**.

Files:

| File | Content |
|---|---|
| `claims_<run>.json` | The claim layer as `pipeline.run_claim_stage` writes it |
| `results.json` | Every number below |
| `claim_inventory.csv` | All 520 claims, empty `label` column |
| `precision_sample.csv` | 20 deterministic matches (seed 4) side by side, `review_status=unreviewed` |

## What the statuses mean (four separate things)

| Axis | Field | Values | What it does **not** mean |
|---|---|---|---|
| Extraction lineage | `lineage.status` | `extraction_exact` (normalized text equals an item of a stored extraction result); `assembly` (copied in by deterministic assembly: CellxGene, structured pathway IDs); `not_in_any_extraction` | Not a citation |
| Merge lineage | `merge.status` | `carried_verbatim`, `not_in_merge_input` (only in an extraction the confidence gate dropped), `reworded_or_introduced_by_merge`, `assembled_after_merge`, `added_after_merge` | Not a judgement on the merge |
| Source attribution | `attribution.status` | `unique` (one ID per evidence kind); `ambiguous` (all candidates kept); `lineage_only` (lineage known, no source span matches); `unresolved` (no lineage, no span); `no_source_text` | An occurrence, not support |
| Scientific verification | `verification` | always `null` (Phase 5) | — |

## 1. Feasibility figures from the design note: reproduced exactly

| Figure | Design note | Phase 4A | Note |
|---|---|---|---|
| Extraction requests mapped to their source | 27/27 | **27/27** (RMS 15, NBL 12; 0 unmapped) | Request hashes re-rendered offline |
| Merged list claims found verbatim in an extraction | 264/274 | **264/274** (RMS 141/149, NBL 123/125) | Normalization changed from `[^a-z0-9]` to Unicode `\W`; no count moved |
| Pathway quotes found in a shown abstract | 30/32 (29 unique) | **30/32 (29 unique)** | Strict rule unchanged |

A new rule, `quote_match_elided`, matches 1 of the 2 remaining quotes: B4GALNT1, "ganglioside biosynthetic process". It applies only to a quote stitched with "...", and only when every fragment occurs in the same abstract.
- That match is reported under its own method name and is not added to the 30.
- The last quote (B4GALNT1, "Glycosphingolipid biosynthesis") has fragments that do not all occur in one shown abstract, so it stays unmatched.

## 2. Coverage, lineage, attribution: per field

Denominator: claims after deduplication. 520 claims from 520 field items, no duplicates in these runs. Every item is in the inventory: **coverage 520/520**.

| Field | Claims | Lineage recovered | Unique | Ambiguous | Lineage only | Unresolved | 1 PMID | >1 PMID | Needs model |
|---|---|---|---|---|---|---|---|---|---|
| functions | 69 | 60 | 12 | 2 | 46 | 9 | 2 | 1 | 55 |
| cellular_states | 133 | 133 (45 CellxGene assembly) | 65 | 14 | 54 | 0 | 11 | 5 | 54 |
| disease_associations | 68 | 67 | 36 | 28 | 4 | 0 | 24 | 28 | 5 |
| druggability_notes (sentences) | 34 | 31 | 0 | 0 | 31 | 3 | 0 | 0 | 34 |
| pathway_details | 167 | 167 (assembly, ID-matched) | 166 | 1 | 0 | 0 | 30 | 1 | 0 |
| interactors | 49 | 49 | 19 | 24 | 6 | 0 | 18 | 5 | 6 |
| **Total** | **520** | **507 (97.5%)** | **298** | **69** | **141** | **12** | **85** | **40** | **154** |

How to read the columns:
- **Unique / ambiguous** count *any* evidence kind: structured IDs, UniProt accession, CellxGene, or PMID.
- **Citation attribution** is the literature columns only:
  - 85/520 claims (16.3%) have exactly one candidate PMID;
  - 40/520 (7.7%) have more than one, and all of them are kept;
  - 395/520 have no PMID candidate.
- **No `no_source_text` claims and no rejected IDs** occurred in these runs. Every pathway Reactome or GO ID and every CellxGene cell type validated against its snapshot.
- **Needs model** is the B-model residual: claims with lineage but no matching span (`lineage_only`), plus those with no lineage (`unresolved`). Ambiguous claims are kept with all their candidates and are not counted here.

## 3. Per gene

| Gene | Claims | Lineage | Unique | Ambiguous | Lineage only | Unresolved | 1 PMID | >1 PMID | Needs model | Abstracts shown | Empty abstracts | Cited, no record |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RMS/CD276 | 29 | 29 | 13 | 4 | 12 | 0 | 4 | 4 | 12 | 20 | 0 | 0 |
| RMS/FGFR4 | 73 | 71 | 46 | 13 | 12 | 2 | 7 | 2 | 14 | 20 | 1 | 0 |
| RMS/GPC3 | 73 | 71 | 41 | 15 | 16 | 1 | 5 | 10 | 18 | 20 | 0 | 0 |
| RMS/MYOD1 | 50 | 50 | 28 | 6 | 16 | 0 | 7 | 2 | 16 | 20 | 1 | 0 |
| RMS/SIX1 | 86 | 82 | 59 | 11 | 12 | 4 | 13 | 3 | 16 | 19 | 0 | 1 |
| NBL/B4GALNT1 | 38 | 36 | 17 | 4 | 15 | 2 | 7 | 4 | 17 | 20 | 0 | 0 |
| NBL/CD276 | 62 | 60 | 27 | 10 | 23 | 2 | 14 | 10 | 25 | 20 | 0 | 0 |
| NBL/GPC2 | 57 | 57 | 35 | 4 | 18 | 0 | 13 | 4 | 18 | 20 | 0 | 0 |
| NBL/MYCN | 52 | 51 | 32 | 2 | 17 | 1 | 15 | 1 | 18 | 20 | 2 | 0 |

Missing source material is recorded, never treated as evidence:
- **4 empty abstracts.** They were shown to the extractor as a bare `PMID:x`:
  - FGFR4: 1
  - MYOD1: 1
  - MYCN: 2

  They are never candidates.
- **SIX1 cites 20 PMIDs but has 19 abstract records.** The missing one is listed under `cited_without_abstract_record`.
- **Titles were never shown to the extractor.** A title-only match goes to `cached_metadata_matches` and is never counted.
- `not_established` names, on every layer:
  - full text;
  - GO evidence codes;
  - OpenTargets evidence-type breakdown;
  - any evidence-type classification.

## 4. The 12 unresolved claims (no lineage, no span)

These were introduced or reworded by the merge model:

| Gene | Field | Claims |
|---|---|---|
| RMS FGFR4 | functions | "regulation of lipid metabolism, glucose and phosphate homeostasis"; "SRC-dependent MMP14 phosphorylation …" |
| RMS GPC3 | functions | "regulation of BMP4 response in limb patterning …" |
| RMS SIX1 | functions | four claims, e.g. "regulates MYC, CCND1, EZR and CCNA1 expression" |
| NBL B4GALNT1 | functions | one claim |
| NBL B4GALNT1 | druggability | one sentence |
| NBL CD276 | druggability | two sentences |
| NBL MYCN | functions | "protein dimerization with MAX" |

One more claim has no lineage but is still attributable: RMS GPC3 "Wilms tumor [role: unknown]" is `not_in_any_extraction`, yet its phrase matches several abstracts, so it is `ambiguous`, not `unresolved`.

All of these are kept.

The remaining residual is 141 `lineage_only` claims. Most of them are paraphrased functions, cellular states and druggability sentences. Only a model can map those to a span:
- the extractor summarizes ("neurite outgrowth support");
- the source says "important for … neurite outgrowth".

## 5. Invariance and cache (both runs)

| Check | RMS | NBL |
|---|---|---|
| `final_annotations.json` byte-identical after the stage | ✅ | ✅ |
| `SCORED_FIELDS` content hash per gene unchanged | ✅ | ✅ |
| Decision keys (`manifest_key`, action menu, `render_state`) unchanged | ✅ | ✅ |
| Ranking recomputed before vs after the stage: byte-identical TSV | ✅ | ✅ |
| Cache layers written other than `claims/` | none | none |
| Cold build | 5 misses | 4 misses |
| Warm replay | 5 hits, artifact byte-identical | 4 hits, artifact byte-identical |

The ranking was also recomputed from the run's own records and compared with the run's own `prioritized_targets.tsv`:
- gene order and `composite` are identical;
- only the `disease_score` column text differs, because outside the pipeline the replay resolves `DISEASE_TERMS` from `run_config`.

That comparison measures the replay harness, not the claim stage. The before/after row above is the invariance check.

## 6. Precision sample

`precision_sample.csv` holds 20 matches drawn at random (seed 4) from the 496 deterministic span matches of tier `extraction_input`. It covers the `phrase_match`, `quote_match` and `quote_match_elided` methods. All rows are marked **unreviewed**.

Visible already, which is why a match is occurrence and not support:
- Several disease matches hit only a list in the abstract. For example, CD276 "osteosarcoma" matches "…highly expressed in pediatric solid tumors including osteosarcoma…".
- Some hit a mention of a different gene. For example, CD276 "rhabdomyosarcoma" matches an abstract about FGFR4.

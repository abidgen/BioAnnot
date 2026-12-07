# Phase 2 — surface evidence: results (2026-12-07)

The expectations in [`expectations.md`](expectations.md) were written **before** the
builder existed and are **not edited** here. This file records what was observed, first
offline (Step 2), then live (final validation).

## Three kinds of evidence in this folder

| What | Where | Origin |
|---|---|---|
| Offline fixtures | `tests/fixtures/surface/` | Saved and trimmed responses (UniProt topology JSON, HPA XML), and CSPA rows for the validation accessions. Captured 2026-12-07 for the tests. |
| Offline results | `tests/test_surface.py` | The builder run on those fixtures (Step 2 checkpoint). |
| Live observations | `live/results.json`, `live/s1_surface_evidence.json` | `live_harness.py`: the real report stage against the live UniProt, HPA and CSPA services, using a fresh cache (S1). |

Comparing the live S1 output with the fixture-built output for each gene shows **identical
scientific content for all seven genes**. The only difference is the source-version strings
the comparison set aside, and those agree too: UniProt `2026_04`, HPA `26`.

## Observed vs expected

| Gene | Expected (fields 1–4) | Observed live | Topology / ECD | Matches |
|---|---|---|---|---|
| CD276 | ok, ok, ok, ok | ok, ok, ok, ok | single_pass_i / yes | yes — see the observation below |
| GPC2 | ok, ok, unavailable, unavailable | same | gpi_anchored / yes | yes |
| FGFR4 | ok, ok, ok, ok | same; CSPA 3 cell lines (RD, Rh28, RH4) | single_pass_i / yes | yes |
| TNFRSF17 | ok, ok, unavailable, ok | same; CSPA 6 B-cell lymphoma cell lines; HPA IF Golgi in A-431/U2OS, labelled cell line | single_pass_iii / yes | yes |
| GPRC5D | ok, ok, ok, unavailable | same | multi_pass / yes | yes |
| MYCN | ok, unavailable, unavailable, unavailable | same; nucleus / nucleoli | — / not established | yes |
| B4GALNT1 | ok, ok, ok, unavailable | same; Golgi apparatus membrane, lumenal domain | single_pass_ii / **no** | yes; GD2 is listed only as a related antigen |

### Observation not anticipated in the expectations

- **CD276 CSPA samples include primary samples.** Expected: CSPA detections "labelled cell
  line". Observed: 36 detections, **31 in cell lines and 5 in primary samples**: Glioblastoma
  exvivo, Melanoma Adh, Melanoma NSph, Adipocytes and Lymphoma. Each detection keeps its own
  sample-type label from `refs/cspa_human_cell_types.tsv`, so neither kind is presented as
  the other. A primary sample in CSPA is a sample of the 2015 study, not a patient cohort for
  any disease context in this pipeline. The expectation row is left as written.
- **CD276's UniProt location is the bare term "Membrane"** (SL-0162, ECO:0000305), not "Cell
  membrane". The interpretation therefore reports `plasma_membrane_annotated: false` and
  `unspecified_membrane_annotated: true`. Its surface presence rests on CSPA mass
  spectrometry, plus the annotated extracellular domain, not on the UniProt location.

## Status semantics (final-validation change)

A field's `status` records **acquisition**. MYCN's membrane field is `ok` because UniProt
returned "Nucleus". What the evidence says is in `surface_evidence.interpretation`:

- `plasma_membrane_annotated`
- `unspecified_membrane_annotated`
- `extracellular_domain_annotated`
- `topology_class`
- `surface_detected_by_mass_spec`

Each flag is `None` ("not established") when its field is not `ok`. Live values:

- MYCN and B4GALNT1: `plasma_membrane_annotated = false`.
- B4GALNT1: `extracellular_domain_annotated = false`.

## Live validation (S1–S3)

### Scenarios

- **S1, live** (fresh cache):
  - 7 UniProt topology fetches.
  - 7 HPA fetches.
  - 7 CSPA lookups.
  - **1** CSPA file download: 2,721,208 bytes, SHA-256 `7502646155bf3f17e8c9b2a1edfbe9f27a169f83534baebe8d4c2e9a7206bf5a`, matching the pin.
  - Every UniProt response's accession matched the request (release `2026_04`).
  - Every HPA response's Ensembl ID matched the request (entry version `26`). HPA's
    release-26 address redirects to www, so release 26 is confirmed by the version
    inside each entry, not by the address.
- **S2, warm replay** (same cache): **0** fetches and **0** downloads. All 21 snapshots were
  cache hits. `surface_evidence` was byte-identical to S1 for all seven genes.
- **S3, feature disabled:**
  - **No retrieval:** 0 fetches.
  - **Records unchanged:** the frozen `baseline_v1` records were byte-identical after the
    report stage ran with the feature off. That covers NB (CD276, GPC2, MYCN, B4GALNT1) and
    RMS (CD276, FGFR4); the other RMS genes are outside the validation set and were not run
    through the stage.
  - **Rankings unchanged:** with the feature off, and also with the S1 surface evidence
    attached to every validation gene, `prioritized_targets.tsv` is **byte-identical** to
    the frozen `baseline_v1` file for both panels:
    - NB TSV sha256: `87645b3f…`
    - RMS TSV sha256: `828552cf…`
  - **Scored fields unchanged:** all `SCORED_FIELDS` values are identical.
- **Report:** `scripts/generate_report.py` ran on each panel with surface evidence attached.
  It rendered 4 (NB) and 2 (RMS) "Surface evidence" sections, each with the
  acquisition-vs-biology note.

### Calls, cost and logs

- **LLM:** 0 calls at the cost boundary; `_call_api` was replaced by a function that raises.
  Calculated API cost $0.00.
- **Logging:** the harness log went through `RedactingFormatter`, and `count_secrets` found 0
  secrets. `.env` was never read: `load_dotenv` was neutralized before import.

### Identity records

- CD276, GPC2, FGFR4, MYCN and B4GALNT1 used their cached identity records from
  `outputs/cache/sources/identity/`.
- TNFRSF17 and GPRC5D had none, so the harness built them from the Step 1 live UniProt/HPA
  lookups. Identity resolution was not run, because it calls NCBI with the environment's
  credentials.

## Source attribution

- **UniProt** (UniProt Consortium), release 2026_04, CC BY 4.0. Topology features and
  subcellular location from `rest.uniprot.org`.
- **Human Protein Atlas** (proteinatlas.org), version 26, CC BY 4.0. Uhlén M et al.,
  *Science* 2015;347:1260419 (tissue); Thul PJ et al., *Science* 2017;356:eaal3321
  (subcellular).
- **Cell Surface Protein Atlas**, Bausch-Fluck D et al., *PLoS One* 2015;10:e0121314, CC0.
  `S1_File.xlsx` (pinned by SHA-256) and the S1 Table sample annotation
  (`refs/cspa_human_cell_types.tsv`).

## Limitations

- **CSPA is a 2015 snapshot of 47 human samples (cell lines and some primary samples).** Not
  being detected there means only "not detected in those samples" (`unavailable`), never
  negative.
  - Of the 1,500 human accessions in Table_A, 8 have no Table_B category (shown empty).
  - The Table_A detection counts agree with the Table_B per-sample matrix for all 1,492
    proteins that have a category.
- **HPA IHC is normal tissue** and uses the consensus tissue block, not per-antibody detail.
  HPA ICC/IF cell lines are pooled across antibodies.
- **HPA release is fail-closed.** When HPA moves past release 26, `surface_hpa` reports
  `failed` until `HPA_RELEASE` is changed deliberately. It is never updated automatically.
- **Membrane classification is literal.** Only UniProt/HPA terms naming the cell or plasma
  membrane, or the cell surface, set `plasma_membrane_annotated`.
- **Open questions on every gene:**
  - antigen density (molecules per cell)
  - surface expression on the disease's own tumour cells
- **The UniProt-topology snapshot expires after 90 days.** HPA and CSPA snapshots never
  expire by age; they are pinned by release and by checksum.

## Close-out (after the live run)

- **What `False` means.** `plasma_membrane_annotated: false` means the retrieved record
  names no plasma membrane. It is an absent annotation, not experimental evidence that the
  protein is absent from the plasma membrane. The report now says so ("not named in the
  retrieved record — an absent annotation, not evidence of absence"), and so does the
  interpretation `note`.
  - The flags in `live/s1_surface_evidence.json` are unchanged.
  - That file was captured before this rewording, so its `note` string is the earlier one.
- **Decision-cache keys.** Switching surface evidence on or off leaves both unchanged:
  - `src/orchestrator.py:manifest_key`, the scored-field hash
  - the rendered decision state (`render_state`) and the offered action menu, which key the
    decision LLM requests

  Tested on the four NB baseline records.
- **For biological sign-off:**
  - **GPC2:** the "Cell membrane" location is by similarity (ECO:0000250), and the GPI
    anchor is by sequence analysis (ECO:0000255). Neither is experimental in UniProt.
  - **CD276:** the bare "Membrane" is a curator inference (ECO:0000305).
  - **CSPA SDM4, SDM5, SDM34 and SDM104:** S1 Table classifies them as `line` but describes
    them as "primary", and gives the mesothelioma diagnosis under "origin". Our context
    therefore showed "primary" as their disease label. These four are CD276 detections only.
    - **Fixed 2026-12-07.** The disease now comes from curated `disease` and
      `disease_basis` columns in `refs/cspa_human_cell_types.tsv`. They hold the source's
      own wording, from its description, origin or sample-name column.
    - Each observation also keeps the verbatim `source_sample_type`, `sample_description`
      and `sample_origin`. A sample-type word is never accepted as a disease.
    - SDM4 and SDM34 now read biphasic malignant pleural mesothelioma, and SDM5 epithelial
      malignant pleural mesothelioma.
    - SDM104 reads "not stated": its origin is a tissue, "pleural mesothelium".
    - `live/s1_surface_evidence.json` predates the fix and still shows the old labels. The
      detections themselves are unchanged.

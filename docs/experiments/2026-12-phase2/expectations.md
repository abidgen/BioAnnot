# Phase 2 — expected surface evidence per validation gene

Written **before** the builder (`src/surface.py`) existed, after the Step 1 entry check had
shown the raw source fields (UniProt topology features, HPA and CSPA coverage). Checked
against the builder's output in `tests/test_surface.py` and the Phase 2 report.

Fields: (1) `membrane_localization`, (2) `extracellular_accessibility`,
(3) `tissue_protein_expression` (HPA IHC, normal tissue), (4) `verified_surface_expression`
(CSPA mass spectrometry only). `unavailable` never means "not on the surface".

| Gene | Topology class | (1) | (2) | (3) | (4) | Notes |
|---|---|---|---|---|---|---|
| CD276 | single-pass (type I) | ok — UniProt "Membrane"; HPA IF "vesicles" labelled **cell line** | ok — extracellular domain annotated (aa 29–466) | ok — HPA IHC, reliability *enhanced* | ok — CSPA high confidence, many samples incl. IMR-32, labelled **cell line** (derived from neuroblastoma), never patient | |
| GPC2 | GPI-anchored | ok — UniProt "Cell membrane", GPI-anchor lipidation | ok — **extracellular via GPI anchor**, never scored non-surface for lacking a TM segment | unavailable — HPA entry has no IHC | unavailable — not detected in the CSPA panel (not negative) | |
| FGFR4 | single-pass (type I) | ok — UniProt "Cell membrane" (plus internal compartments) | ok — extracellular domain annotated | ok — HPA IHC, *approved* | ok — CSPA: RD, Rh28, RH4, labelled **cell line** (derived from rhabdomyosarcoma) | |
| TNFRSF17 | single-pass (type III) | ok — UniProt "Cell membrane"; HPA IF "golgi apparatus" in A-431/U2OS labelled **cell line** | ok — extracellular domain annotated | unavailable — no HPA IHC | ok — CSPA: B-cell lymphoma lines, labelled **cell line** | IF in unrelated lines must not read as plasma-cell evidence |
| GPRC5D | multi-pass (7 TM) | ok — UniProt "Cell membrane" | ok — extracellular segments annotated | ok — HPA IHC, *approved* | unavailable — not in CSPA | |
| MYCN | no membrane topology | ok — UniProt "Nucleus"; HPA IF nucleoli/nucleoplasm, **cell line** | unavailable — no topology annotation (not negative) | unavailable — no HPA IHC | unavailable — not in CSPA | negative control: nothing claims surface |
| B4GALNT1 | single-pass (type II), Golgi | ok — UniProt "Golgi apparatus membrane" | ok, but **no extracellular domain**: annotated domains are lumenal and cytoplasmic | ok — HPA IHC, *enhanced* (Golgi pattern) | unavailable — not in CSPA | GD2 listed only as a **related antigen** (B4GALNT1 biosynthesizes it); never surface evidence for the B4GALNT1 protein |

Always listed as open questions: antigen density (molecules per cell), and surface
expression on the disease's own tumour cells (patient samples). No source here measures
either.

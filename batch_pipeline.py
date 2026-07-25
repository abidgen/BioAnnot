"""Batch API variant for >= 50 genes (CLAUDE.md Step 9).

Fetches all sources synchronously, submits one Anthropic Message Batch
(~50% cheaper), polls until it ends, then merges (single-source) and builds
the same network/prioritization outputs as pipeline.py.

Run:  python batch_pipeline.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from dotenv import load_dotenv

load_dotenv()

from src.config import config
from src.utils import (
    setup_logging,
    load_gene_list,
    load_ref_set,
    load_disease_context,
)
from src.disease_terms import ensure_disease_terms
from src.census_tissue import ensure_census_tissue
from src.gene_aliases import ensure_gene_aliases
from src.fetchers.pubmed import search_pmids, fetch_abstracts
from src.fetchers.uniprot import fetch_uniprot
from src.fetchers.opentargets import fetch_opentargets
from src.extractor import (
    ANNOTATION_TOOL,
    EXTRACTION_MODEL,
    build_system_prompt,
    _truncate_words,
    _format_uniprot_text,
    _format_opentargets_text,
)
from src.llm import get_client
from src.merger import merge_annotations
from src.network import (
    build_target_network,
    compute_priority_scores,
    save_network,
    save_prioritized_tsv,
)
from pipeline import RUN_DIR, _update_latest_pointer

# Extraction model is env-driven (EXTRACTION_MODEL) via src.extractor, so batch
# and standard pipelines stay on the same model without a second hardcoded value.
BATCH_MODEL = EXTRACTION_MODEL
# Batch extraction is single-source (no merge), so a smaller cap than the
# interactive pipeline's config.max_tokens is sufficient for one annotation.
MAX_TOKENS = 1024
POLL_INTERVAL_SECONDS = 60

log = logging.getLogger("bio_annot.batch")


async def _fetch_gene(gene: str, semaphore: asyncio.Semaphore) -> tuple[str, str]:
    """Fetch all sources for one gene and assemble its combined input text."""
    async with semaphore:
        pmids = await search_pmids(gene)
        abstracts = await fetch_abstracts(pmids)
        pubmed_block = "\n\n".join(
            f"PMID:{a['pmid']}\n{a['abstract']}" for a in abstracts
        )

        up_data = await fetch_uniprot(gene)
        uniprot_text = _format_uniprot_text(up_data) if up_data else ""

        ot_data = await fetch_opentargets(gene)
        ot_text = _format_opentargets_text(ot_data) if ot_data else ""

    combined_text = "\n\n".join([pubmed_block, uniprot_text, ot_text])
    # Truncate to the same ~3000-word budget the extractor enforces, so a
    # gene with lots of literature can't overflow the batch request context.
    return gene, _truncate_words(combined_text)


async def fetch_all(genes: list[str]) -> list[tuple[str, str]]:
    """Fetch (gene, combined_text) pairs for every gene, N at a time."""
    semaphore = asyncio.Semaphore(config.semaphore_limit)
    return await asyncio.gather(*[_fetch_gene(g, semaphore) for g in genes])


def main() -> None:
    (RUN_DIR / "raw").mkdir(parents=True, exist_ok=True)
    setup_logging(config.log_level, log_dir=RUN_DIR)
    _update_latest_pointer(RUN_DIR)
    log.info("Run output directory: %s", RUN_DIR)

    genes = load_gene_list("inputs/target_genes.txt")
    reactome_ref = load_ref_set("refs/reactome_pathways.txt")
    # Auto-derive disease terms from DISEASE_CONTEXT (MeSH + LLM, cached) before
    # resolving the context, unless DISEASE_TERMS is set manually. One-time.
    asyncio.run(ensure_disease_terms(config.disease_context))
    asyncio.run(ensure_census_tissue(config.disease_context))
    # Gene-alias derivation must precede fetch_all — search_pmids reads the cache.
    asyncio.run(ensure_gene_aliases(genes))
    disease_context = load_disease_context()
    # Same rationale as pipeline.py: name the models in the log so a later
    # comparison never has to infer them from config history.
    log.info("Models: extraction=%s merge=%s", BATCH_MODEL, config.merge_model)
    log.info("Running in disease context: %s", disease_context["context"])
    log.info("Census tissue(s): %s", config.census_tissue)
    log.info("Batch processing %d genes", len(genes))

    # 1. Fetch all source text synchronously.
    gene_texts = asyncio.run(fetch_all(genes))

    client = get_client()

    # Build the system prompt once so every request shares a byte-identical
    # system+tools prefix. Marking it cache_control: ephemeral (the tool schema
    # already carries one) lets the Batch API serve the expanded prompt from the
    # prompt cache across all gene requests instead of re-billing it each time.
    system_blocks = [
        {
            "type": "text",
            "text": build_system_prompt(),
            "cache_control": {"type": "ephemeral"},
        }
    ]

    # 2. Build batch requests.
    requests = [
        {
            "custom_id": f"gene-{gene}",
            "params": {
                "model": BATCH_MODEL,
                "max_tokens": MAX_TOKENS,
                # Pin to 0 to match the interactive extractor (src/extractor.py):
                # faithful structured extraction, reproducible across reruns.
                "temperature": 0.0,
                "tools": ANNOTATION_TOOL,
                "tool_choice": {"type": "tool", "name": "annotate_target"},
                "system": system_blocks,
                "messages": [
                    {"role": "user", "content": f"Gene: {gene}\n\n{combined_text}"}
                ],
            },
        }
        for gene, combined_text in gene_texts
    ]

    # 3. Submit and persist the batch id.
    batch = client.messages.batches.create(requests=requests)
    log.info("Submitted batch %s", batch.id)
    print(f"Batch ID: {batch.id}")
    with open(RUN_DIR / "batch_id.txt", "w", encoding="utf-8") as f:
        f.write(batch.id + "\n")

    # 4. Poll until the batch ends.
    while batch.processing_status != "ended":
        time.sleep(POLL_INTERVAL_SECONDS)
        batch = client.messages.batches.retrieve(batch.id)
        log.info("Batch %s status=%s counts=%s", batch.id, batch.processing_status, batch.request_counts)

    # 5. Collect results.
    raw_annotations: dict = {}
    for result in client.messages.batches.results(batch.id):
        gene = result.custom_id.replace("gene-", "")
        if result.result.type != "succeeded":
            log.warning("Batch request for %s did not succeed: %s", gene, result.result.type)
            continue
        tool_use = next(
            (b for b in result.result.message.content if b.type == "tool_use"), None
        )
        if tool_use is None:
            log.warning("No tool_use block in result for %s", gene)
            continue
        raw_annotations[gene] = [tool_use.input]  # single source; no merge needed

    # 6. Merge pass (single-source merge just validates pathway names).
    # merge_annotations is a coroutine (it routes multi-source merges through
    # src.llm.call_tool); batch results are single-source so no API call fires,
    # but we still await it. Run the whole pass under one event loop.
    final_annotations: dict = {}

    async def _merge_all() -> None:
        for gene, sources in raw_annotations.items():
            merged, _usage = await merge_annotations(gene, sources, reactome_ref)
            final_annotations[gene] = merged
            with open(
                RUN_DIR / "raw" / f"{gene}_raw.json", "w", encoding="utf-8"
            ) as f:
                json.dump(sources, f, indent=2)

    asyncio.run(_merge_all())

    final_json_path = RUN_DIR / "final_annotations.json"
    with open(final_json_path, "w", encoding="utf-8") as f:
        json.dump(final_annotations, f, indent=2)
    log.info(
        "Wrote %d annotations → %s", len(final_annotations), final_json_path
    )

    # 7. Build network and prioritize — same as pipeline.py.
    G = build_target_network(final_annotations)
    save_network(G, str(RUN_DIR / "target_network.gpickle"))
    scores = compute_priority_scores(G, disease_context["context"])
    save_prioritized_tsv(scores, str(RUN_DIR / "prioritized_targets.tsv"))
    log.info("Top 5 targets: %s", [s["gene"] for s in scores[:5]])


if __name__ == "__main__":
    main()

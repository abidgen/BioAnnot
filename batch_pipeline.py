"""Batch API variant for >= 50 genes (~50% cheaper LLM calls).

Batch mode is the live pipeline with its LLM calls deferred to the Message
Batches API — not a separate implementation (plan Step 4b):

  1. **Record extraction requests.** Run the live fetch + extract stages for
     every gene with a :class:`~src.cache.llm_cache.RequestRecorder` active:
     each would-be API call records its exact rendered request (keyed by
     ``llm_request_hash``) and returns a placeholder instead.
  2. **Batch them**, then store each result in the ``extract`` cache layer
     exactly as a live call would have.
  3. **Record + batch merge requests** the same way (they need the extraction
     results, so this is a second, successive batch — v1 runs two rounds).
  4. **Run ``pipeline.main()``**: every LLM call is now a cache hit, so the
     output — five-tier pathway provenance, STRING/GTEx/CellxGene, tractability,
     known drugs, report-only sources — is structurally identical to live mode.

Because each source is extracted separately (as in live mode), the old
combined-text truncation that could cut the UniProt/OpenTargets sections off
behind ~20 abstracts no longer exists.

Run:  python batch_pipeline.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from dotenv import load_dotenv

load_dotenv()

import pipeline  # noqa: E402
from src.cache.layers import CachePolicy  # noqa: E402
from src.cache.llm_cache import LLMCacheScope, RequestRecorder, recording  # noqa: E402
from src.config import config  # noqa: E402
from src.disease_terms import ensure_disease_terms  # noqa: E402
from src.census_tissue import ensure_census_tissue  # noqa: E402
from src.gene_aliases import ensure_gene_aliases  # noqa: E402
from src.llm import get_client  # noqa: E402
from src.utils import load_gene_list, setup_logging  # noqa: E402

POLL_INTERVAL_SECONDS = 60

log = logging.getLogger("bio_annot.batch")


# ── 1/3: record requests by running the live stages ─────────────────────────

async def record_extractions(genes: list[str], cfg, policy: CachePolicy) -> RequestRecorder:
    recorder = RequestRecorder()
    sem = asyncio.Semaphore(cfg.semaphore_limit)

    async def one(gene):
        async with sem:
            snapshots = await pipeline.run_fetch_stage(gene, cfg, policy)
            with recording(recorder):
                await pipeline.run_extract_stage(gene, snapshots, cfg, policy)

    await asyncio.gather(*(one(g) for g in genes))
    return recorder


async def record_merges(genes: list[str], cfg, policy: CachePolicy) -> RequestRecorder:
    """Extraction is cached by now; record the merge each gene would make."""
    recorder = RequestRecorder()
    for gene in genes:
        snapshots = await pipeline.run_fetch_stage(gene, cfg, policy)
        extracted = await pipeline.run_extract_stage(gene, snapshots, cfg, policy)
        sources = pipeline.gate_sources(gene, extracted, cfg)
        with recording(recorder):
            await pipeline.run_merge_stage(gene, sources, cfg, policy)
    return recorder


# ── 2: one Message Batch per round ──────────────────────────────────────────

def batch_request(request_hash: str, params: dict) -> dict:
    """The Batch API form of exactly what src/llm.py:_call_api would send."""
    return {
        "custom_id": request_hash,
        "params": {
            "model": params["model"],
            "max_tokens": params["max_tokens"],
            "system": [{"type": "text", "text": params["system"],
                        "cache_control": {"type": "ephemeral"}}],
            # Same effort as the live call (src/llm.py) — it is part of the
            # request hash, so a mismatch would make batch results unusable.
            "output_config": {"format": {"type": "json_schema",
                                         "schema": params["schema"]},
                              **({"effort": params["effort"]}
                                 if params.get("effort") else {})},
            "messages": params["messages"],
        },
    }


def run_batch(client, recorder: RequestRecorder, label: str,
              poll_seconds: float = POLL_INTERVAL_SECONDS) -> list:
    """Submit, persist the batch id, poll until ended, return the results."""
    requests = [batch_request(h, r["params"]) for h, r in recorder.requests.items()]
    batch = client.messages.batches.create(requests=requests)
    log.info("Submitted %s batch %s (%d requests)", label, batch.id, len(requests))
    with open(pipeline.RUN_DIR / "batch_ids.txt", "a", encoding="utf-8") as f:
        f.write(f"{label}\t{batch.id}\n")
    while batch.processing_status != "ended":
        time.sleep(poll_seconds)
        batch = client.messages.batches.retrieve(batch.id)
        log.info("Batch %s status=%s counts=%s", batch.id, batch.processing_status,
                 batch.request_counts)
    return list(client.messages.batches.results(batch.id))


def store_results(results: list, recorder: RequestRecorder, cfg,
                  policy: CachePolicy) -> dict[str, int]:
    """Write each result into its cache layer the way a live call would, and
    log every outcome in the attempt log. Returns outcome counts."""
    counts = {"ok": 0, "refused": 0, "failed": 0}
    for result in results:
        request_hash = result.custom_id
        req = recorder.requests.get(request_hash)
        if req is None:
            continue
        scope = LLMCacheScope(policy, req["layer"], req["gene"], cfg.refusal_max_attempts)
        outcome, data = _parse(result)
        scope.log_attempt(request_hash, req["label"], outcome)
        if outcome == "ok":
            usage = dict(getattr(result.result.message.usage, "__dict__", {}) or {})
            usage["model"] = getattr(result.result.message, "model", None) or req["params"]["model"]
            scope.store(request_hash, req["label"], data, usage)
            counts["ok"] += 1
        else:
            counts["refused" if outcome == "refused" else "failed"] += 1
            log.warning("%s: batch outcome %s", req["label"], outcome)
    return counts


def _parse(result) -> tuple[str, dict | None]:
    if result.result.type != "succeeded":
        return f"batch_{result.result.type}", None
    message = result.result.message
    if message.stop_reason == "refusal":
        return "refused", None
    if message.stop_reason == "max_tokens":
        return "TruncatedOutputError", None
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        return "MissingOutputError", None
    try:
        return "ok", json.loads(text)
    except json.JSONDecodeError:
        return "SchemaValidationError", None


async def prime_cache(genes: list[str], cfg, client,
                      poll_seconds: float = POLL_INTERVAL_SECONDS) -> dict:
    """Rounds 1–2: batch every extraction, then every merge, into the cache."""
    policy = CachePolicy.from_config(cfg)
    summary = {}
    for label, record in (("extract", record_extractions), ("merge", record_merges)):
        recorder = await record(genes, cfg, policy)
        if not recorder.requests:
            log.info("No %s requests to batch (all cached)", label)
            continue
        results = await asyncio.to_thread(run_batch, client, recorder, label, poll_seconds)
        summary[label] = store_results(results, recorder, cfg, policy)
    return summary


def main() -> None:
    (pipeline.RUN_DIR / "raw").mkdir(parents=True, exist_ok=True)
    setup_logging(config.log_level, log_dir=pipeline.RUN_DIR)
    genes = load_gene_list(config.gene_list)

    async def run() -> None:
        # Same startup derivations as pipeline.main(), needed before recording
        # (they shape the PubMed query and therefore the rendered requests).
        await ensure_disease_terms(config.disease_context)
        await ensure_census_tissue(config.disease_context)
        await ensure_gene_aliases(genes)
        log.info("Batch-priming %d genes (extraction=%s merge=%s)",
                 len(genes), config.extraction_model, config.merge_model)
        summary = await prime_cache(genes, config, get_client())
        log.info("Batch outcomes: %s", summary)
        # Everything is cached now: the live pipeline produces the outputs.
        await pipeline.main()

    asyncio.run(run())


if __name__ == "__main__":
    main()

"""Cached per-(source, gene) snapshots — one wrapper for every fetcher.

:func:`fetch_snapshot` is the single path every source fetch goes through:
it keys the request (``source_query_key``), serves a fresh cached snapshot when
allowed, otherwise calls the fetcher, classifies the result into an evidence
status, hashes the content (``source_content_hash``), and writes the snapshot
only when the status is cacheable — a ``failed`` fetch is never persisted, so
the next run simply retries.

A re-fetch under the same query key that returns the same content hash is a
true hit for every downstream consumer (their keys are built from the content
hash); a changed content hash is a real, valid miss.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from src.cache.hashing import content_hash, stable_hash
from src.cache.layers import SOURCE_ADAPTER_VERSION, CachePolicy, dependency
from src.cache.store import utc_now_iso
from src.evidence import is_cacheable

log = logging.getLogger("bio_annot.cache.sources")


def source_query_key(source: str, gene: str, query: dict) -> str:
    """Identity of WHAT was requested: source, gene, query params, adapter version."""
    return stable_hash({
        "source": source,
        "gene": gene,
        "adapter_version": SOURCE_ADAPTER_VERSION.get(source, 1),
        "query": query,
    })


async def fetch_snapshot(
    policy: CachePolicy,
    source: str,
    gene: str,
    query: dict,
    fetch: Callable[[], Awaitable[Any]],
    classify: Callable[[Any], str],
    *,
    layer_prefix: str = "sources",
) -> dict:
    """Return the snapshot record for (source, gene, query), fetching on a miss.

    Record: ``{source, gene, query_key, status, source_content_hash, fetched_at,
    data, cache_hit, dependency}``. Exceptions from ``fetch`` propagate (the
    caller decides whether a failure is fatal); nothing is written for them.
    """
    layer_name = f"{layer_prefix}/{source}"
    key = source_query_key(source, gene, query)
    layer = policy.layer(layer_name)

    if policy.can_read(layer_name):
        cached = layer.read(gene, key)
        if cached is not None:
            log.debug("%s %s: snapshot hit (%s)", source, gene, key)
            return _finish(cached, layer_name, gene, key, hit=True)

    data = await fetch()
    status = classify(data)
    record = {
        "source": source,
        "gene": gene,
        "query_key": key,
        "query": query,
        "status": status,
        "source_content_hash": content_hash(data),
        "fetched_at": utc_now_iso(),
        "data": data,
    }
    if policy.enabled and is_cacheable(status):
        record = layer.write(gene, key, record)
    return _finish(record, layer_name, gene, key, hit=False)


def _finish(record: dict, layer_name: str, gene: str, key: str, hit: bool) -> dict:
    out = dict(record)
    out["cache_hit"] = hit
    out["dependency"] = dependency(layer_name, gene, key, record["source_content_hash"])
    return out

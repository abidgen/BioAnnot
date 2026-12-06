"""The per-gene assembly layer (``final/``) — plan Step 1b.

Assembly is purely deterministic given its inputs: the consumed source
snapshots, the consumed LLM results (extraction + merge), the Reactome and
synonym reference files, the assembly-affecting config, and
:data:`ASSEMBLY_VERSION`. No LLM call happens here.

Two keys:

* ``lookup_key`` — computable *before* any fetch (gene + every declared
  source/extract/merge/assembly config field + reference fingerprints +
  versions), so a warm run can still short-circuit without loading every
  snapshot.
* ``assembly_key`` — the provenance identity: a hash of the consumed
  dependency hashes. Stored on the record.

A lookup hit is only served after **both** checks pass for every recorded
dependency: it is still fresh (TTL / frozen policy) and it still holds the
same content hash. ``scoring_profile`` and scoring weights are never part of
either key — scores are computed panel-wide, post hoc, from the assembled
records.
"""

from __future__ import annotations

import logging

from src.cache import fields as F
from src.cache.hashing import stable_hash
from src.cache.layers import CachePolicy, read_dependency

log = logging.getLogger("bio_annot.cache.assembly")

LAYER = "final"

# Bump when reconciliation/attach/enrich logic changes the assembled record.
ASSEMBLY_VERSION = 1


def _key_layers() -> list[str]:
    """Every declared source layer plus extract/merge/assembly — derived from
    the declarations so a new source is keyed without editing this module."""
    sources = {l for ls in F.CONFIG_FIELD_LAYERS.values() for l in ls
               if l.startswith("source:")}
    return sorted(sources) + [F.EXTRACT, F.MERGE, F.ASSEMBLY]


def lookup_key(gene: str, config, fingerprints: dict, versions: dict) -> str:
    return stable_hash({
        "gene": gene,
        "config": {layer: F.config_slice(config, layer) for layer in _key_layers()},
        "fingerprints": fingerprints,
        "versions": {**versions, "assembly": ASSEMBLY_VERSION},
    })


def assembly_key(deps: list[dict], fingerprints: dict, config) -> str:
    return stable_hash({
        "deps": sorted((d["layer"], d["key"], d["hash"]) for d in deps),
        "fingerprints": fingerprints,
        "assembly_config": F.config_slice(config, F.ASSEMBLY),
        "assembly_version": ASSEMBLY_VERSION,
    })


def read(policy: CachePolicy, gene: str, key: str) -> tuple[dict, list[dict]] | None:
    """Return ``(record, dependency_records)`` when the lookup hits and every
    dependency is still fresh and identical; else None (walk down the layers)."""
    if not policy.can_read(LAYER):
        return None
    stored = policy.layer(LAYER).read(gene, key)
    if stored is None:
        return None
    dep_records = []
    for dep in stored.get("deps", []):
        record = read_dependency(policy, dep)
        if record is None:
            log.info("Gene %s: assembly dependency %s/%s changed or expired — "
                     "re-assembling", gene, dep["layer"], dep["key"])
            return None
        dep_records.append(record)
    return stored["record"], dep_records


def write(policy: CachePolicy, gene: str, key: str, record: dict,
          deps: list[dict], fingerprints: dict, config) -> None:
    if not policy.enabled:
        return
    policy.layer(LAYER).write(gene, key, {
        "gene": gene,
        "assembly_key": assembly_key(deps, fingerprints, config),
        "deps": deps,
        "record": record,
    })

"""Layer registry, FORCE-flag semantics, and dependency references (plan Step 1b).

Five layers share the one :class:`~src.cache.store.CacheLayer` implementation::

    sources/{source}   per-(source, gene) snapshots, keyed by source_query_key
    panels/{source}    cohort-level snapshots (cBioPortal), keyed by study + gene set
    extract            one record per extraction LLM call, keyed by llm_request_hash
    merge              one record per merge LLM call, keyed by llm_request_hash
    final              per-gene assembly, validated against its recorded dependencies

Freshness is declared per layer: a TTL in days, or ``None`` for a frozen
snapshot (never stale by age). LLM layers are frozen — a request hash fully
identifies the call, and re-running it is a deliberate FORCE, not an expiry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.cache.store import CacheLayer

# Freshness policy per source snapshot (days; None = frozen snapshot).
SOURCE_TTL_DAYS: dict[str, float | None] = {
    "pubmed": 30,       # new literature appears continuously
    "uniprot": 90,
    "opentargets": 90,  # quarterly platform releases
    "string": 180,
    "cellxgene": None,  # pinned by census_version in the query key
    "cbioportal": None,  # panel data must not change under an analysis
    "cbioportal_gene": None,  # derived per-gene summary of the frozen panel
    "depmap": None,     # pinned by depmap_release
    "chembl": 90,
    "chembl_antigen": 90,
    "clinicaltrials": 14,
    "clinicaltrials_antigen": 14,
    "surface_uniprot": 90,
    "surface_hpa": None,   # pinned by hpa_release in the query key
    "surface_cspa": None,  # static 2015 dataset, pinned by checksum
    "identity": 180,
}

# Bump a source's adapter version when its fetcher's output shape/semantics
# change, so old snapshots stop matching.
SOURCE_ADAPTER_VERSION: dict[str, int] = {
    **{name: 1 for name in SOURCE_TTL_DAYS},
    # 2: profiled/altered kept per alteration type; "any alteration" requires
    # profiling for every type (was: profiled by any profile).
    "cbioportal": 2,
    "cbioportal_gene": 2,
}


def layer_ttl(layer_name: str) -> float | None:
    if layer_name.startswith(("sources/", "panels/")):
        return SOURCE_TTL_DAYS.get(layer_name.split("/", 1)[1])
    return None


@dataclass(frozen=True)
class CachePolicy:
    """Which layers may be *read* this run. Writes always happen when enabled.

    ``FORCE_RERUN`` bypasses all five layers; ``FORCE_REFETCH_SOURCES`` only the
    source/panel snapshots (extraction etc. still reuse when the re-fetched
    content hash is unchanged); ``FORCE_REMERGE`` only merge + assembly.
    """

    root: Path
    enabled: bool = True
    read_sources: bool = True
    read_extract: bool = True
    read_merge: bool = True
    read_final: bool = True

    @classmethod
    def from_config(cls, config) -> "CachePolicy":
        if not config.enable_cache:
            return cls(Path(config.cache_dir), enabled=False, read_sources=False,
                       read_extract=False, read_merge=False, read_final=False)
        rerun = config.force_rerun
        refetch = rerun or getattr(config, "force_refetch_sources", False)
        remerge = rerun or config.force_remerge
        return cls(
            Path(config.cache_dir),
            read_sources=not refetch,
            read_extract=not rerun,
            read_merge=not remerge,
            read_final=not (remerge or refetch),
        )

    def layer(self, name: str) -> CacheLayer:
        return CacheLayer(self.root, name, layer_ttl(name))

    def can_read(self, name: str) -> bool:
        if not self.enabled:
            return False
        if name.startswith(("sources/", "panels/")):
            return self.read_sources
        # Orchestrator decisions depend on the assembled record, so they are
        # re-decided whenever merge/assembly is forced.
        return {"extract": self.read_extract, "merge": self.read_merge,
                "decisions": self.read_merge, "final": self.read_final}.get(name, True)


def dependency(layer: str, prefix: str, key: str, content: str) -> dict:
    """A reference to a consumed cache record and the content hash it had."""
    return {"layer": layer, "prefix": prefix, "key": key, "hash": content}


def hash_field(layer_name: str) -> str:
    """The content-identity field of a layer's records."""
    if layer_name.startswith(("sources/", "panels/")):
        return "source_content_hash"
    return "llm_result_hash"


def read_dependency(policy: CachePolicy, dep: dict) -> dict | None:
    """The referenced record if it still exists, is fresh, and still holds the
    same content hash — the identity check a TTL alone would miss — else None."""
    record = policy.layer(dep["layer"]).read(dep["prefix"], dep["key"])
    if record is None or record.get(hash_field(dep["layer"])) != dep["hash"]:
        return None
    return record

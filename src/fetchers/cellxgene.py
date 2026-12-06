"""CellxGene Census single-cell expression fetcher.

Grounds the LLM-extracted ``cellular_states`` field in measured per-cell-type
expression: for a gene and a broad tissue (default lung), it returns the mean
expression in each cell type, restricted to cell types with enough cells to be
trustworthy.

Heavy lifting (opening the S3-backed census, scanning cell metadata) runs in a
worker thread via ``asyncio.to_thread`` so the async pipeline's event loop is
not blocked. The expensive query result is cached to disk per (gene, tissue);
the ``cellxgene_census`` import is deferred into the query path so importing this
module never requires the package to be installed (e.g. when ENABLE_CELLXGENE
is off).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import config
from tenacity import (
    before_sleep_log,
    retry as _tenacity_retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger("bio_annot.cellxgene")

# The shared utils.retry only catches httpx errors, but the census stack fails
# through TileDB/S3 (botocore, tiledbsoma), not httpx. Use a census-specific
# retry that catches any exception, backs off longer (S3 throttling), and logs
# each attempt with the exception type via before_sleep_log.
_retry_log = logging.getLogger("bio_annot.cellxgene.retry")
census_retry = _tenacity_retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(min=5, max=60),
    retry=retry_if_exception_type(Exception),
    before_sleep=before_sleep_log(_retry_log, logging.WARNING),
    reraise=True,
)

# Pin the census version for reproducibility — "latest" drifts as new releases
# land, which would silently change results between runs. Centralized in
# src.config (env-configurable).
CENSUS_VERSION = config.census_version
CENSUS_MIN_CELLS = config.census_min_cells
CACHE_DIR = Path(config.census_cache_dir)
ENABLE_CELLXGENE = config.enable_cellxgene

CENSUS_ORGANISM = "Homo sapiens"
DEFAULT_TISSUE = "lung"


def _parse_tissues(value) -> list[str]:
    """Normalize a tissue spec (comma-separated string or list) to a tissue list.

    ``config.census_tissue`` holds a comma-separated string (one or more
    ``tissue_general`` values, set by ``src.census_tissue`` auto-derivation or a
    manual ``CENSUS_TISSUE`` override). Empty → ``["lung"]``.
    """
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    tissues = [str(t).strip() for t in items if str(t).strip()]
    return tissues or [DEFAULT_TISSUE]


def _tissue_key(tissues: list[str]) -> str:
    """Stable, order-independent cache-filename key for a tissue set.

    Sorted + spaces→hyphens + ``+``-joined, so ``["adrenal gland", "central
    nervous system"]`` → ``adrenal-gland+central-nervous-system`` and a single
    ``["lung"]`` stays ``lung`` (backward-compatible with old single-tissue caches).
    """
    return "+".join(sorted(t.replace(" ", "-") for t in tissues))


def _cache_path(gene: str, tissue_key: str) -> Path:
    """Per-(census version, gene, tissue-set) cache file. The version is part of
    the path so a CENSUS_VERSION bump can never serve the old release's data.
    min_cells is applied after load, not here, so changing CENSUS_MIN_CELLS
    reuses one cache file rather than refetching."""
    return CACHE_DIR / CENSUS_VERSION / f"{gene}_{tissue_key}.json"


def _load_cache(gene: str, tissue: str) -> dict | None:
    """Return cached per-cell-type stats, or None if absent/unreadable."""
    path = _cache_path(gene, tissue)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("CellxGene cache unreadable (%s); refetching: %s", exc, path)
        return None


def _write_cache(gene: str, tissue: str, stats: dict) -> None:
    """Atomically write per-cell-type stats to the cache."""
    path = _cache_path(gene, tissue)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    tmp.rename(path)  # atomic: a partial write never looks complete


def _get_anndata(census, gene: str, tissues: list[str]):
    """Slice the census to one gene across one or more tissues (primary cells only).

    Uses ``tissue_general in [...]`` so a disease spanning multiple tissues pools
    all their cells; per-cell-type means stay correct because cell_type is
    orthogonal to tissue (same cell type across tissues just gets more cells).

    get_anndata's column-selection kwarg was renamed across cellxgene_census
    releases (``column_names`` dict → ``obs_column_names``/``var_column_names``),
    so try the newer form and fall back to the older one.
    """
    import cellxgene_census

    tissue_list = ", ".join(f"'{t}'" for t in tissues)
    common = dict(
        organism=CENSUS_ORGANISM,
        measurement_name="RNA",
        X_name="raw",
        var_value_filter=f"feature_name == '{gene}'",
        # is_primary_data == True drops cells duplicated across datasets, so a
        # cell is never counted twice in the per-cell-type mean.
        obs_value_filter=(
            f"tissue_general in [{tissue_list}] and is_primary_data == True"
        ),
    )
    try:
        return cellxgene_census.get_anndata(
            census,
            **common,
            obs_column_names=["cell_type"],
            var_column_names=["feature_name"],
        )
    except TypeError:
        return cellxgene_census.get_anndata(
            census,
            **common,
            column_names={"obs": ["cell_type"], "var": ["feature_name"]},
        )


@census_retry
def _query_census(gene: str, tissues: list[str]) -> dict:
    """Blocking census query → ``{cell_type: {"mean": float, "n_cells": int}}``.

    Computes the per-cell-type mean of raw counts and the cell count across the
    given tissue set, unfiltered (the caller applies min_cells). Returns an empty
    dict if the gene/tissues combination has no cells. Runs in a worker thread —
    never call directly from the event loop.
    """
    import cellxgene_census  # noqa: F401 — defer import; presence checked here

    log.info(
        "CellxGene: querying census %s for %s in tissue_general=%s",
        CENSUS_VERSION,
        gene,
        tissues,
    )
    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        adata = _get_anndata(census, gene, tissues)

    if adata.n_obs == 0 or adata.n_vars == 0:
        log.warning("CellxGene: no cells for %s in %s", gene, tissues)
        return {}

    # adata.X is cells × 1 (single gene); densify the column and group by type.
    matrix = adata.X
    expr = (
        np.asarray(matrix.todense()).ravel()
        if hasattr(matrix, "todense")
        else np.asarray(matrix).ravel()
    )
    frame = pd.DataFrame(
        {"cell_type": adata.obs["cell_type"].to_numpy(), "expr": expr}
    )
    agg = frame.groupby("cell_type", observed=True)["expr"].agg(["mean", "size"])

    stats = {
        str(cell_type): {"mean": float(row["mean"]), "n_cells": int(row["size"])}
        for cell_type, row in agg.iterrows()
    }
    log.info(
        "CellxGene: %s/%s → %d cell types, %d cells total",
        gene,
        tissues,
        len(stats),
        int(adata.n_obs),
    )
    return stats


async def fetch_cellxgene(
    gene: str,
    tissue: str | list[str] | None = None,
    min_cells: int | None = None,
) -> dict[str, float]:
    """Mean per-cell-type expression for a gene across a tissue set, from Census.

    The tissue set comes from ``config.census_tissue`` (resolved at call time so it
    reflects the ``src.census_tissue`` auto-derivation done at startup) unless an
    explicit ``tissue`` is passed. A comma-separated string or list yields a
    ``tissue_general in [...]`` query pooling all their cells.

    Returns ``{cell_type: mean_expr}`` (raw-count mean), restricted to cell types
    with at least ``min_cells`` cells and sorted by descending mean expression.
    Results are cached to ``CENSUS_CACHE_DIR/{gene}_{tissue_key}.json``. Returns
    ``{}`` if the fetcher is disabled (ENABLE_CELLXGENE) or there is no data.
    """
    min_cells = CENSUS_MIN_CELLS if min_cells is None else min_cells
    if not ENABLE_CELLXGENE:
        log.info("CellxGene disabled (ENABLE_CELLXGENE); skipping %s", gene)
        return {}
    return filter_stats(await fetch_cellxgene_stats(gene, tissue), min_cells)


async def fetch_cellxgene_stats(
    gene: str, tissue: str | list[str] | None = None
) -> dict[str, dict]:
    """Unfiltered ``{cell_type: {"mean", "n_cells"}}`` for a gene across a tissue
    set (side-cached per census version). The pipeline snapshots this and applies
    ``census_min_cells`` afterwards via :func:`filter_stats`, so a min-cells
    change re-filters cached data instead of re-querying Census."""
    tissues = _parse_tissues(tissue if tissue is not None else config.census_tissue)
    tissue_key = _tissue_key(tissues)
    gene = gene.upper()  # census feature_name uses HGNC symbols
    stats = _load_cache(gene, tissue_key)
    if stats is None:
        stats = await asyncio.to_thread(_query_census, gene, tissues)
        _write_cache(gene, tissue_key, stats)
    return stats


def filter_stats(stats: dict[str, dict], min_cells: int) -> dict[str, float]:
    """``{cell_type: mean}`` for cell types with ≥ ``min_cells`` cells, sorted by
    descending mean (vectorized over the stats table)."""
    if not stats:
        return {}
    frame = pd.DataFrame.from_dict(stats, orient="index")
    kept = frame.loc[frame["n_cells"] >= min_cells, "mean"]
    kept = kept.sort_values(ascending=False, kind="stable")
    return {str(k): float(v) for k, v in kept.items()}

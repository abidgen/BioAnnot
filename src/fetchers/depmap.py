"""DepMap gene essentiality (plan Step 3a) — report-only, pinned release.

Download discipline: files already present under ``refs/depmap/<release>/``
are used as-is (the portal's listing currently sits behind a browser check, so
manual placement is the normal path). Otherwise the release's files are fetched **once, in main(),
before gene processing** (:func:`ensure_release`), behind an ``asyncio.Lock``,
streamed to a ``.part`` file, integrity-checked (MD5 when the release listing
publishes one, plus a header/structure check), then atomically renamed. Never
"on first use" from concurrent per-gene tasks.

Statistics (:func:`gene_dependency`), vectorized over models with pandas:
  * ONE dependency definition: Chronos gene effect (``CRISPRGeneEffect``) below
    ``threshold`` (default −0.5). CERES is a different quantity and is not mixed in.
  * Disease-matched lineage and all other lineages reported **separately**, each
    with n, mean, median, SD, a t-based 95% CI of the mean and the fraction
    dependent — small lineage n is visible, never hidden behind a bare mean.
  * DepMap's own common-essential call (``CRISPRInferredCommonEssentials``) —
    a broadly essential gene has no therapeutic window however strong its effect.
  * The disease → DepMap lineage mapping is explicit config, never inferred.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import re
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.aio import loop_local

log = logging.getLogger("bio_annot.depmap")

FILES_LISTING = "https://depmap.org/portal/api/download/files"
DATA_PAGE = "https://depmap.org/portal/data_page/?tab=allData"
GENE_EFFECT = "CRISPRGeneEffect.csv"
MODELS = "Model.csv"
COMMON_ESSENTIALS = "CRISPRInferredCommonEssentials.csv"
RELEASE_FILES = (GENE_EFFECT, MODELS, COMMON_ESSENTIALS)
DEFINITION = "Chronos gene effect (CRISPRGeneEffect) < {threshold}"

_lock = loop_local(asyncio.Lock)
_COLUMN = re.compile(r"^(?P<symbol>[^ ]+) \((?P<entrez>\d+)\)$")


class DepMapIntegrityError(RuntimeError):
    """A downloaded file failed its checksum or structure check."""


class DepMapManualDownloadRequired(RuntimeError):
    """The portal answered with a browser check page instead of the file listing
    (seen live 2026-12-06: Cloudflare Turnstile), so files must be placed by hand."""


def manual_download_message(release: str, target: Path, missing: list[str]) -> str:
    return (f"DepMap's download listing needs a browser check and can't be fetched "
            f"automatically. Download {', '.join(missing)} for release {release!r} from "
            f"{DATA_PAGE} and save them in {target}/ — the pipeline uses files found "
            f"there without downloading.")


def release_dir(root: Path, release: str) -> Path:
    return Path(root) / re.sub(r"[^A-Za-z0-9._-]+", "_", release)


def parse_lineage_map(spec: str) -> dict[str, list[str]]:
    """``"neuroblastoma=Neuroblastoma|Peripheral Nervous System; rms=..."`` →
    ``{disease: [labels]}`` (lower-cased disease keys)."""
    out: dict[str, list[str]] = {}
    for part in (spec or "").split(";"):
        if "=" in part:
            disease, labels = part.split("=", 1)
            out[disease.strip().lower()] = [x.strip() for x in labels.split("|") if x.strip()]
    return out


def _check_structure(path: Path, name: str) -> None:
    header = pd.read_csv(path, nrows=0).columns
    expected = {GENE_EFFECT: lambda h: any(_COLUMN.match(c) for c in h),
                MODELS: lambda h: {"ModelID", "OncotreeLineage"} <= set(h),
                COMMON_ESSENTIALS: lambda h: len(h) >= 1}[name]
    if not expected(header):
        raise DepMapIntegrityError(f"{name}: unexpected header {list(header)[:5]}")


async def _download(client: httpx.AsyncClient, url: str, dest: Path, md5: str | None,
                    name: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.md5()
    try:
        async with client.stream("GET", url, follow_redirects=True) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                async for chunk in resp.aiter_bytes():
                    f.write(chunk)
                    digest.update(chunk)
        if md5 and digest.hexdigest() != md5:
            raise DepMapIntegrityError(f"{name}: MD5 mismatch")
        _check_structure(tmp, name)
        tmp.replace(dest)  # atomic: a partial/corrupt download never looks complete
    finally:
        tmp.unlink(missing_ok=True)


async def ensure_release(release: str, root: Path,
                         client: httpx.AsyncClient | None = None) -> Path:
    """Make sure ``release``'s files exist under ``root`` (download once)."""
    target = release_dir(root, release)
    async with _lock():
        missing = [f for f in RELEASE_FILES if not (target / f).exists()]
        if not missing:
            return target
        target.mkdir(parents=True, exist_ok=True)
        own = client is None
        client = client or httpx.AsyncClient(timeout=600.0)
        try:
            resp = await client.get(FILES_LISTING)
            resp.raise_for_status()
            if ("html" in resp.headers.get("content-type", "").lower()
                    or resp.text.lstrip()[:1] == "<"):
                raise DepMapManualDownloadRequired(
                    manual_download_message(release, target, missing))
            # dtype=str: an all-digit MD5 would otherwise parse as an int and skip the check.
            listing = pd.read_csv(io.StringIO(resp.text), dtype=str)
            rows = listing[listing["release"] == release]
            for name in missing:
                match = rows[rows["filename"] == name]
                if match.empty:
                    raise DepMapIntegrityError(f"{name} not listed for release {release!r}")
                row = match.iloc[0]
                md5 = row.get("md5_hash")
                log.info("DepMap: downloading %s (%s)", name, release)
                await _download(client, row["url"], target / name,
                                md5 if isinstance(md5, str) and md5.strip() else None, name)
        finally:
            if own:
                await client.aclose()
    return target


class DepMapRelease:
    """A loaded release: gene effect (models × Entrez), models, common essentials."""

    def __init__(self, directory: Path, release: str):
        self.release = release
        effect = pd.read_csv(directory / GENE_EFFECT, index_col=0)
        matches = [_COLUMN.match(c) for c in effect.columns]
        effect.columns = [int(m.group("entrez")) if m else -1 for m in matches]
        self.effect = effect.loc[:, effect.columns != -1]
        self.models = pd.read_csv(directory / MODELS).set_index("ModelID")
        ce = pd.read_csv(directory / COMMON_ESSENTIALS)
        self.common_essential = {int(m.group("entrez")) for v in ce.iloc[:, 0].astype(str)
                                 if (m := _COLUMN.match(v))}


def _summary(values: pd.Series, threshold: float) -> dict:
    v = values.dropna().to_numpy(dtype=float)
    n = int(v.size)
    if n == 0:
        return {"n": 0}
    mean, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "median": float(np.median(v)), "sd": sd,
            "ci95_mean": [mean - half, mean + half] if n > 1 else None,
            "fraction_dependent": float((v < threshold).mean())}


def gene_dependency(data: DepMapRelease, entrez: int | None, lineage_labels: list[str],
                    threshold: float) -> dict:
    """Per-gene essentiality summary. ``status``: ok / unavailable (gene not
    screened or no validated Entrez ID) / not_profiled (no model in the mapped
    lineage)."""
    base = {"release": data.release, "definition": DEFINITION.format(threshold=threshold),
            "lineage_labels": lineage_labels}
    if entrez is None or entrez not in data.effect.columns:
        return {"status": "unavailable", **base}
    models = data.models.reindex(data.effect.index)
    labels = {x.lower() for x in lineage_labels}
    in_lineage = (models["OncotreeLineage"].astype(str).str.lower().isin(labels)
                  | models.get("OncotreePrimaryDisease", pd.Series(index=models.index,
                                                                   dtype=str))
                  .astype(str).str.lower().isin(labels)).to_numpy()
    col = data.effect[entrez]
    result = {
        **base,
        "status": "ok" if in_lineage.any() else "not_profiled",
        "common_essential": entrez in data.common_essential,
        "disease_lineage": _summary(col[in_lineage], threshold),
        "other_lineages": _summary(col[~in_lineage], threshold),
    }
    return result

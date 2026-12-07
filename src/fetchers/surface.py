"""Surface-protein evidence fetchers (V2 Phase 2): UniProt topology, HPA, CSPA.

Three free public sources, each fetched into its **own** snapshot so the
existing ``uniprot`` snapshot, every extraction prompt and every
extraction/merge cache key stay untouched. No LLM is involved anywhere.

* **UniProt topology** — a second, field-restricted call for the validated
  accession: ``Transmembrane``, ``Topological domain``, ``Signal``,
  ``Lipidation`` (GPI anchor), ``Intramembrane`` and the curated subcellular
  location/topology. Version: the ``X-UniProt-Release`` response header.
  Licence CC BY 4.0.
* **Human Protein Atlas** — the per-gene XML (the most complete per-gene
  format) from ``v{release}.proteinatlas.org``: the consensus IHC normal-tissue
  block (tissue, cell type, level, reliability) and the ICC/IF subcellular
  location with the **cell lines** it was measured in. The current release
  redirects to www, so the XML's own ``entry version`` is checked against the
  configured release; a mismatch is a failure, never silent mixing. Licence
  CC BY 4.0. No rate limit is published; one request per gene.
* **Cell Surface Protein Atlas (CSPA)** — mass-spectrometry Cell Surface
  Capture of N-glycoproteins on 47 human samples (Bausch-Fluck et al. 2015,
  PLoS One 10:e0121314, CC0). ``S1_File.xlsx`` is downloaded once to
  ``refs/cspa/`` and checked against its SHA-256; per-sample context comes from
  ``refs/cspa_human_cell_types.tsv`` (derived from the paper's S1 Table).

Each fetcher returns ``{}`` when the source has no record for the gene (the
caller classifies that ``unavailable``) and raises on a transport failure
(the caller records ``failed``).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import httpx

from src.aio import loop_local
from src.utils import retry
from src.xlsx import read_sheet

log = logging.getLogger("bio_annot.surface")

UNIPROT_TOPOLOGY_URL = "https://rest.uniprot.org/uniprotkb/{accession}.json"
UNIPROT_TOPOLOGY_FIELDS = ("accession,gene_primary,ft_transmem,ft_topo_dom,ft_signal,"
                           "ft_lipid,ft_intramem,cc_subcellular_location")
TOPOLOGY_FEATURES = frozenset({"Transmembrane", "Topological domain", "Signal",
                               "Lipidation", "Intramembrane"})

HPA_XML_URL = "https://v{release}.proteinatlas.org/{ensembl_id}.xml"

CSPA_URL = "https://wollscheidlab.org/CSPA/data/S1_File.xlsx"
CSPA_SHA256 = "7502646155bf3f17e8c9b2a1edfbe9f27a169f83534baebe8d4c2e9a7206bf5a"
CSPA_FILE = Path("refs/cspa/S1_File.xlsx")
CSPA_CONTEXT_FILE = Path("refs/cspa_human_cell_types.tsv")
CSPA_TABLE_A_COLUMNS = frozenset({"organism", "Experiment tag", "ID_link",
                                  "protein probability", "num unique peps"})
CSPA_TABLE_B_COLUMNS = ("Organisme", "ID_link", "CSPA category")
CSPA_VERSION = "CSPA 2015 (Bausch-Fluck et al., PLoS One 10:e0121314), S1_File"

USER_AGENT = {"User-Agent": "bioannot-surface/1"}
_cspa_lock = loop_local(asyncio.Lock)


# ── UniProt topology ─────────────────────────────────────────────────────────

def parse_uniprot_topology(entry: dict, release: str = "") -> dict:
    """The topology-relevant part of a UniProt entry (JSON)."""
    features = [
        {"type": f["type"],
         "start": (f.get("location") or {}).get("start", {}).get("value"),
         "end": (f.get("location") or {}).get("end", {}).get("value"),
         "description": f.get("description") or "",
         "evidence_codes": sorted({e.get("evidenceCode") for e in f.get("evidences") or []
                                   if e.get("evidenceCode")})}
        for f in entry.get("features") or [] if f.get("type") in TOPOLOGY_FEATURES]
    locations = []
    for comment in entry.get("comments") or []:
        if comment.get("commentType") != "SUBCELLULAR LOCATION":
            continue
        for loc in comment.get("subcellularLocations") or []:
            locations.append({
                "location": (loc.get("location") or {}).get("value", ""),
                "topology": (loc.get("topology") or {}).get("value", ""),
                "evidence_codes": sorted({e.get("evidenceCode") for e in
                                          (loc.get("location") or {}).get("evidences") or []
                                          if e.get("evidenceCode")}),
            })
    return {"accession": entry.get("primaryAccession", ""), "release": release,
            "features": features, "subcellular_locations": locations}


@retry
async def fetch_uniprot_topology(accession: str | None,
                                 client: httpx.AsyncClient | None = None) -> dict:
    if not accession:
        return {}
    own = client is None
    client = client or httpx.AsyncClient(timeout=30.0, headers=USER_AGENT)
    try:
        resp = await client.get(UNIPROT_TOPOLOGY_URL.format(accession=accession),
                                params={"fields": UNIPROT_TOPOLOGY_FIELDS})
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        return parse_uniprot_topology(resp.json(), resp.headers.get("x-uniprot-release", ""))
    finally:
        if own:
            await client.aclose()


# ── Human Protein Atlas ──────────────────────────────────────────────────────

class HPAVersionMismatch(RuntimeError):
    """HPA served a different release than the one configured."""


def _text(el) -> str:
    return (el.text or "").strip() if el is not None else ""


def parse_hpa_xml(xml_text: str | bytes) -> dict:
    """Consensus IHC normal-tissue data and ICC/IF location from an HPA entry."""
    root = ET.fromstring(xml_text)
    entry = root.find("entry")
    if entry is None:
        return {}
    ensembl = next((i.get("id") for i in entry.findall("identifier")
                    if i.get("db") == "Ensembl"), "")
    ihc = None
    for te in entry.findall("tissueExpression"):
        if te.get("technology") == "IHC" and te.get("assayType") == "tissue":
            tissues = []
            for d in te.findall("data"):
                tissue = d.find("tissue")
                tissues.append({
                    "tissue": _text(tissue),
                    "organ": tissue.get("organ", "") if tissue is not None else "",
                    "level": _text(d.find("level")),
                    "cell_types": [{"cell_type": _text(tc.find("cellType")),
                                    "level": _text(tc.find("level"))}
                                   for tc in d.findall("tissueCell")],
                })
            ihc = {"summary": _text(te.find("summary")),
                   "reliability": _text(te.find("verification")), "tissues": tissues}
            break
    if_block = None
    consensus = entry.find("cellExpression")
    if consensus is not None:
        lines = {}
        for ab in entry.findall("antibody"):
            for ce in ab.findall("cellExpression"):
                for cl in ce.iter("cellLine"):
                    lines[_text(cl)] = {"cell_line": _text(cl), "organ": cl.get("organ", ""),
                                        "cellosaurus_id": cl.get("cellosaurusID", "")}
        if_block = {
            "summary": _text(consensus.find("summary")),
            "reliability": _text(consensus.find("verification")),
            "locations": [{"status": loc.get("status", ""), "location": _text(loc),
                           "go_id": loc.get("GOId", "")} for loc in consensus.iter("location")],
            "cell_lines": [lines[k] for k in sorted(lines)],
        }
    return {"ensembl_id": ensembl, "version": entry.get("version", ""),
            "url": entry.get("url", ""), "ihc_normal_tissue": ihc,
            "subcellular_if": if_block}


@retry
async def fetch_hpa(ensembl_id: str | None, release: str,
                    client: httpx.AsyncClient | None = None) -> dict:
    """The parsed HPA entry; ``{}`` when the gene is not in HPA."""
    if not ensembl_id:
        return {}
    ensembl_id = ensembl_id.split(".", 1)[0]
    own = client is None
    client = client or httpx.AsyncClient(timeout=60.0, headers=USER_AGENT,
                                         follow_redirects=True)
    try:
        resp = await client.get(HPA_XML_URL.format(release=release, ensembl_id=ensembl_id))
        if resp.status_code == 404:
            return {}
        resp.raise_for_status()
        data = parse_hpa_xml(resp.content)
    finally:
        if own:
            await client.aclose()
    if data and data["version"] != str(release):
        raise HPAVersionMismatch(f"HPA served version {data['version']!r}, configured "
                                 f"HPA_RELEASE={release!r}")
    return data


# ── Cell Surface Protein Atlas ───────────────────────────────────────────────

class CSPAChecksumError(RuntimeError):
    """The CSPA table does not match its pinned SHA-256."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def _download_cspa(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=120.0, headers=USER_AGENT,
                                 follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content


async def ensure_cspa_file(path: Path = CSPA_FILE, url: str = CSPA_URL,
                           sha256: str = CSPA_SHA256) -> Path:
    """The pinned CSPA table at ``path``, downloading it if absent or corrupt.

    Only bytes whose SHA-256 matches the pin ever reach ``path``: the download is
    checked in memory, written to a uniquely named temporary file in the same
    directory, flushed to disk, then atomically renamed. An interrupted or
    corrupt download leaves ``path`` absent (or as it was), never partial. An
    existing file is re-verified on every call, so a damaged cache copy is
    replaced rather than parsed.
    """
    async with _cspa_lock():
        if path.exists():
            if await asyncio.to_thread(sha256_file, path) == sha256:
                return path
            log.warning("CSPA file %s fails its SHA-256 check; downloading again", path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = await _download_cspa(url)
        digest = hashlib.sha256(content).hexdigest()
        if digest != sha256:
            raise CSPAChecksumError(f"CSPA download SHA-256 {digest} != pinned {sha256}")
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        load_cspa_index.cache_clear()
        log.info("CSPA table downloaded and verified (sha256 %s…)", sha256[:12])
        return path


@lru_cache(maxsize=2)
def load_cspa_index(path: str) -> dict[str, dict]:
    """Human CSPA detections by UniProt accession: category + per-sample rows."""
    index: dict[str, dict] = {}
    rows = read_sheet(path, "Table_A")
    header = [h.strip() for h in next(rows, [])]
    missing = CSPA_TABLE_A_COLUMNS - set(header)
    if missing:
        raise ValueError(f"CSPA Table_A lacks columns {sorted(missing)}: not the pinned layout")
    for r in rows:
        d = dict(zip(header, r))
        if d.get("organism", "").strip() != "Human" or not d.get("ID_link"):
            continue
        index.setdefault(d["ID_link"].strip(), {"category": "", "detections": []})[
            "detections"].append({
                "experiment_tag": d.get("Experiment tag", "").strip(),
                "protein_probability": d.get("protein probability", ""),
                "unique_peptides": d.get("num unique peps", ""),
            })
    rows = read_sheet(path, "Table_B")
    if [h.strip() for h in next(rows, [])][:3] != list(CSPA_TABLE_B_COLUMNS):
        raise ValueError("CSPA Table_B header is not the pinned layout")
    for r in rows:
        if len(r) > 2 and r[0].strip() == "Human" and r[1].strip() in index:
            index[r[1].strip()]["category"] = r[2].strip()
    return index


@lru_cache(maxsize=1)
def load_cspa_context(path: str = str(CSPA_CONTEXT_FILE)) -> dict[str, dict]:
    """Per-sample context (sample type, description, origin) by experiment tag."""
    with open(path, newline="", encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    return {r["experiment_tag"]: r for r in csv.DictReader(lines, delimiter="\t")}


async def fetch_cspa(accession: str | None, path: Path = CSPA_FILE,
                     sha256: str = CSPA_SHA256) -> dict:
    """CSPA human detections for the accession; ``{}`` when it was not detected."""
    if not accession:
        return {}
    await ensure_cspa_file(path, sha256=sha256)
    entry = (await asyncio.to_thread(load_cspa_index, str(path))).get(accession)
    if not entry or not entry["detections"]:
        return {}
    return {"accession": accession, "dataset": CSPA_VERSION, **entry}

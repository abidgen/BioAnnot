"""DepMap (plan Step 3a): download discipline, statistics, modality conditioning."""

import asyncio
import hashlib

import httpx
import pytest

from src import modality as md
from src.fetchers import depmap as dm

EFFECT = ("ModelID,MYCN (4613),CD276 (80381),RPL3 (6122)\n"
          "M1,-1.2,0.1,-2.0\nM2,-0.9,0.0,-2.1\nM3,-0.1,-0.1,-1.9\nM4,0.0,0.2,-2.2\n")
MODELS = ("ModelID,OncotreeLineage,OncotreePrimaryDisease\n"
          "M1,Peripheral Nervous System,Neuroblastoma\nM2,Peripheral Nervous System,"
          "Neuroblastoma\nM3,Lung,Lung Adenocarcinoma\nM4,Breast,Breast Carcinoma\n")
ESSENTIALS = "Essentials\nRPL3 (6122)\n"
FILES = {dm.GENE_EFFECT: EFFECT, dm.MODELS: MODELS, dm.COMMON_ESSENTIALS: ESSENTIALS}


def _client(downloads, bad_md5=False):
    listing = "release,filename,url,md5_hash\n" + "".join(
        f"R1,{name},https://x/{name},{'0' * 32 if bad_md5 else hashlib.md5(body.encode()).hexdigest()}\n"
        for name, body in FILES.items())

    async def handler(request):
        if request.url.path.endswith("/files"):
            return httpx.Response(200, text=listing)
        name = request.url.path.rsplit("/", 1)[1]
        downloads.append(name)
        await asyncio.sleep(0.01)
        return httpx.Response(200, text=FILES[name])
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_concurrent_first_access_downloads_each_file_once(tmp_path):
    downloads = []

    async def go():
        async with _client(downloads) as client:
            await asyncio.gather(*(dm.ensure_release("R1", tmp_path, client)
                                   for _ in range(4)))
    asyncio.run(go())
    assert sorted(downloads) == sorted(FILES)


def test_checksum_failure_raises_and_leaves_no_file(tmp_path):
    async def go():
        async with _client([], bad_md5=True) as client:
            await dm.ensure_release("R1", tmp_path, client)
    with pytest.raises(dm.DepMapIntegrityError):
        asyncio.run(go())
    assert not list(dm.release_dir(tmp_path, "R1").glob("*.csv*"))


def test_browser_check_page_asks_for_manual_download(tmp_path):
    page = "<!DOCTYPE html><html><title>DepMap — Verification</title></html>"
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text=page, headers={"content-type": "text/html"})))

    async def go():
        async with client:
            await dm.ensure_release("DepMap Public 24Q4", tmp_path, client)
    with pytest.raises(dm.DepMapManualDownloadRequired) as err:
        asyncio.run(go())
    msg = str(err.value)
    assert dm.GENE_EFFECT in msg and "DepMap_Public_24Q4" in msg and dm.DATA_PAGE in msg


def test_manually_placed_files_skip_the_network(tmp_path):
    target = dm.release_dir(tmp_path, "R1")
    target.mkdir()
    for name, body in FILES.items():
        (target / name).write_text(body)
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: pytest.fail(f"unexpected request {r.url}")))
    assert asyncio.run(dm.ensure_release("R1", tmp_path, client)) == target


@pytest.fixture
def release(tmp_path):
    for name, body in FILES.items():
        (tmp_path / name).write_text(body)
    return dm.DepMapRelease(tmp_path, "R1")


def test_lineage_and_other_lineages_reported_separately(release):
    r = dm.gene_dependency(release, 4613, ["Neuroblastoma"], -0.5)
    assert r["status"] == "ok"
    assert r["disease_lineage"]["n"] == 2 and r["disease_lineage"]["fraction_dependent"] == 1.0
    assert r["other_lineages"]["n"] == 2 and r["other_lineages"]["fraction_dependent"] == 0.0
    assert r["disease_lineage"]["ci95_mean"][0] < r["disease_lineage"]["mean"]
    assert "Chronos" in r["definition"] and r["common_essential"] is False


def test_common_essential_flag(release):
    assert dm.gene_dependency(release, 6122, ["Neuroblastoma"], -0.5)["common_essential"]


def test_statuses(release):
    assert dm.gene_dependency(release, 9999, ["Neuroblastoma"], -0.5)["status"] == "unavailable"
    assert dm.gene_dependency(release, None, ["Neuroblastoma"], -0.5)["status"] == "unavailable"
    assert dm.gene_dependency(release, 4613, ["Glioma"], -0.5)["status"] == "not_profiled"


def test_lineage_map_is_explicit_config():
    m = dm.parse_lineage_map("neuroblastoma=Neuroblastoma|Peripheral Nervous System; x=Y")
    assert m == {"neuroblastoma": ["Neuroblastoma", "Peripheral Nervous System"], "x": ["Y"]}
    assert dm.parse_lineage_map("") == {}


# --- modality conditioning: from the target's OWN tractability ---------------

def _tract(*buckets):
    return {"buckets": [{"id": i, "modality": m} for i, m in buckets]}


def test_approved_small_molecule_outranks_weak_antibody_hint():
    fgfr4 = _tract(("Approved Drug", "SM"), ("UniProt loc high conf", "AB"))
    assert md.classify_modality(fgfr4)["modality_class"] == md.SMALL_MOLECULE


def test_clinical_antibody_target():
    cd276 = _tract(("Advanced Clinical", "AB"))
    assert md.classify_modality(cd276)["modality_class"] == md.ANTIBODY


def test_protac_only_and_none():
    assert md.classify_modality(_tract(("Literature", "PR")))["modality_class"] == md.PROTAC
    assert md.classify_modality({})["modality_class"] == md.NONE


def test_essentiality_relevance_is_modality_specific():
    assert "irrelevant" in md.ESSENTIALITY_RELEVANCE[md.ANTIBODY]
    assert "therapeutic mechanism" in md.ESSENTIALITY_RELEVANCE[md.SMALL_MOLECULE]

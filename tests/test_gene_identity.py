"""Gene identity resolution (plan Step 1c) against a mocked HGNC/UniProt/OT/NCBI."""

import asyncio
import json

import httpx

from src import gene_identity as gi


def _hgnc(docs):
    return {"response": {"numFound": len(docs), "docs": docs}}


B4GALNT1 = {"hgnc_id": "HGNC:4117", "symbol": "B4GALNT1", "entrez_id": "2583",
            "uniprot_ids": ["Q00973"], "ensembl_gene_id": "ENSG00000135454"}


def _client(hgnc_by_url, *, uniprot_gene="B4GALNT1", ot_symbol="B4GALNT1",
            entrez_name="B4GALNT1", fail_uniprot=False):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "genenames.org" in url:
            for fragment, docs in hgnc_by_url.items():
                if fragment in url:
                    return httpx.Response(200, json=_hgnc(docs))
            return httpx.Response(200, json=_hgnc([]))
        if "uniprot.org" in url:
            if fail_uniprot:
                raise httpx.ConnectError("down")
            return httpx.Response(200, json={"genes": [{"geneName": {"value": uniprot_gene}}],
                                             "organism": {"taxonId": 9606}})
        if "opentargets" in url:
            return httpx.Response(200, json={"data": {"target": {"approvedSymbol": ot_symbol}}})
        if "esummary" in url:
            gid = request.url.params["id"]
            return httpx.Response(200, json={"result": {gid: {"name": entrez_name}}})
        return httpx.Response(404)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _resolve(symbol, **kw):
    async def go():
        async with _client(**kw) as client:
            return await gi.resolve_gene_identity(symbol, client)
    return asyncio.run(go())


def test_all_axes_validate_for_a_clean_gene():
    rec = _resolve("B4GALNT1", hgnc_by_url={"fetch/symbol/B4GALNT1": [B4GALNT1]})
    assert rec["hgnc_symbol"] == "B4GALNT1" and rec["resolved_via"] == "approved"
    assert {a: x["status"] for a, x in rec["xrefs"].items()} == {
        "entrez_id": "ok", "uniprot_accession": "ok", "ensembl_id": "ok"}
    assert gi.validated(rec, "entrez_id") == "2583"
    assert gi.classify_identity(rec) == "ok"


def test_owning_source_disagreement_is_mismatch_not_trusted():
    rec = _resolve("B4GALNT1", hgnc_by_url={"fetch/symbol/B4GALNT1": [B4GALNT1]},
                   ot_symbol="SOMETHING_ELSE")
    assert rec["xrefs"]["ensembl_id"]["status"] == "mismatch"
    assert gi.validated(rec, "ensembl_id") is None      # fetchers fall back
    assert gi.validated(rec, "uniprot_accession") == "Q00973"


def test_multiple_uniprot_accessions_are_ambiguous():
    doc = {**B4GALNT1, "uniprot_ids": ["Q00973", "A0A000"]}
    rec = _resolve("B4GALNT1", hgnc_by_url={"fetch/symbol/B4GALNT1": [doc]})
    assert rec["xrefs"]["uniprot_accession"]["status"] == "ambiguous"
    assert rec["xrefs"]["uniprot_accession"]["candidates"] == ["Q00973", "A0A000"]


def test_previous_symbol_resolves_to_current():
    rec = _resolve("GALGT", hgnc_by_url={"fetch/prev_symbol/GALGT": [B4GALNT1]})
    assert rec["hgnc_symbol"] == "B4GALNT1" and rec["resolved_via"] == "previous_symbol"


def test_ambiguous_alias_is_not_guessed():
    rec = _resolve("XYZ", hgnc_by_url={"fetch/alias_symbol/XYZ": [B4GALNT1, B4GALNT1]})
    assert rec["hgnc_symbol"] is None and rec["resolved_via"] == "ambiguous_alias_symbol"
    assert gi.classify_identity(rec) == "unavailable"


def test_validator_transport_error_is_failed_so_not_cached():
    rec = _resolve("B4GALNT1", hgnc_by_url={"fetch/symbol/B4GALNT1": [B4GALNT1]},
                   fail_uniprot=True)
    assert rec["xrefs"]["uniprot_accession"]["status"] == "unchecked"
    assert gi.classify_identity(rec) == "failed"


def test_related_antigen_is_typed_and_not_an_alias():
    rec = _resolve("B4GALNT1", hgnc_by_url={"fetch/symbol/B4GALNT1": [B4GALNT1]})
    (antigen,) = rec["related_antigens"]
    assert antigen["antigen"] == "GD2" and antigen["relationship"] == "biosynthesizes"
    assert antigen["antigen_chembl_id"] == "CHEMBL3390823"
    assert "GD2" not in json.dumps(rec["xrefs"])
    assert gi.related_antigens("TP53") == []

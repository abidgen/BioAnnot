"""Every NCBI E-utilities request goes through src.ncbi.ncbi_get (one limiter)."""

import asyncio
from pathlib import Path

import httpx

from src import gene_identity, ncbi

ROOT = Path(__file__).resolve().parents[1]


def test_no_module_calls_eutils_directly():
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
                 if p.name != "ncbi.py" and "eutils.ncbi.nlm.nih.gov" in p.read_text()]
    assert offenders == [], f"use src.ncbi.ncbi_get instead: {offenders}"


def test_ncbi_get_adds_policy_params_and_waits_on_the_shared_limiter(monkeypatch):
    seen, waits = [], []
    monkeypatch.setattr(ncbi.config, "ncbi_api_key", "KEY")
    monkeypatch.setattr(ncbi.config, "ncbi_email", "x@example.org")

    async def fake_wait():
        waits.append(1)
    monkeypatch.setattr(ncbi.NCBI_LIMITER, "wait", fake_wait)

    def handler(request):
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"result": {"4613": {"name": "MYCN"}}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await gene_identity.check_entrez(c, "4613", "MYCN")
    assert asyncio.run(go()) == "ok"
    assert waits == [1]
    assert seen[0]["api_key"] == "KEY" and seen[0]["email"] == "x@example.org"

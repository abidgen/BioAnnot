"""Shared NCBI E-utilities access: endpoints, policy params, one rate limiter.

NCBI allows 3 requests/s per client, 10 with an API key, across *all*
E-utilities endpoints. Every NCBI request in the process — PubMed, gene
identity, gene aliases, MeSH disease terms — must go through :func:`ncbi_get`
so they share one limiter; separate limiters (or none) let concurrent stages
burst past the policy and get 429s (seen live 2026-12-06: identity checks for
5 genes at once were rate-limited, leaving Entrez IDs unvalidated).
"""

from __future__ import annotations

import httpx

from src.aio import RateLimiter
from src.config import config

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ESEARCH_URL = f"{EUTILS}/esearch.fcgi"
ESUMMARY_URL = f"{EUTILS}/esummary.fcgi"
EFETCH_URL = f"{EUTILS}/efetch.fcgi"

NCBI_LIMITER = RateLimiter(10.0 if config.ncbi_api_key else 3.0)


def entrez_params() -> dict[str, str]:
    """Policy params: contact email (NCBI requirement) and optional API key."""
    params: dict[str, str] = {}
    if config.ncbi_email:
        params["email"] = config.ncbi_email
    if config.ncbi_api_key:
        params["api_key"] = config.ncbi_api_key
    return params


async def ncbi_get(client: httpx.AsyncClient, url: str, params: dict) -> httpx.Response:
    """Rate-limited GET with the policy params added; raises on HTTP errors."""
    await NCBI_LIMITER.wait()
    resp = await client.get(url, params={**params, **entrez_params()})
    resp.raise_for_status()
    return resp

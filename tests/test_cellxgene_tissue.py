"""Multi-tissue query construction in src/fetchers/cellxgene.py.

Verifies tissue-spec parsing, the order-independent cache key, and that the
Census query is built as a ``tissue_general in [...]`` filter (mocking
cellxgene_census.get_anndata to capture the kwargs).
"""

import types

import pytest

from src.fetchers import cellxgene as cx


def test_parse_tissues_comma_string():
    assert cx._parse_tissues("adrenal gland, central nervous system") == \
        ["adrenal gland", "central nervous system"]


def test_parse_tissues_list_and_empty():
    assert cx._parse_tissues(["lung", " brain "]) == ["lung", "brain"]
    assert cx._parse_tissues("") == ["lung"]      # default
    assert cx._parse_tissues(None) == ["lung"]


def test_tissue_key_sorted_and_hyphenated():
    # Order-independent, spaces → hyphens, +-joined.
    a = cx._tissue_key(["central nervous system", "adrenal gland"])
    b = cx._tissue_key(["adrenal gland", "central nervous system"])
    assert a == b == "adrenal-gland+central-nervous-system"
    assert cx._tissue_key(["lung"]) == "lung"     # single-tissue back-compat


def test_get_anndata_builds_in_filter(monkeypatch):
    captured = {}

    def fake_get_anndata(census, **kwargs):
        captured.update(kwargs)
        return "adata"

    fake_mod = types.SimpleNamespace(get_anndata=fake_get_anndata)
    monkeypatch.setitem(__import__("sys").modules, "cellxgene_census", fake_mod)

    cx._get_anndata(object(), "MYCN", ["adrenal gland", "central nervous system"])
    assert (
        captured["obs_value_filter"]
        == "tissue_general in ['adrenal gland', 'central nervous system'] "
           "and is_primary_data == True"
    )
    assert captured["var_value_filter"] == "feature_name == 'MYCN'"


def test_get_anndata_single_tissue_still_in_filter(monkeypatch):
    captured = {}
    fake_mod = types.SimpleNamespace(
        get_anndata=lambda census, **kw: captured.update(kw) or "adata")
    monkeypatch.setitem(__import__("sys").modules, "cellxgene_census", fake_mod)

    cx._get_anndata(object(), "TP53", ["lung"])
    assert captured["obs_value_filter"] == \
        "tissue_general in ['lung'] and is_primary_data == True"

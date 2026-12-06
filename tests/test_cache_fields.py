"""Every PipelineConfig field declares which cache layers it affects (Step 1b).

A new config field with no declaration fails here — the guard that would have
caught pubmed_include_gene_field, fuzzy_threshold, census_min_cells and
max_tokens being absent from every cache key.
"""

import dataclasses

from src.cache import fields as F
from src.config import PipelineConfig


def test_every_config_field_is_declared():
    assert F.undeclared_fields(PipelineConfig) == set()


def test_no_stale_declarations():
    names = {f.name for f in dataclasses.fields(PipelineConfig)}
    assert set(F.CONFIG_FIELD_LAYERS) - names == set()
    assert F.NO_CACHE_EFFECT - names == set()


def test_declared_and_no_effect_are_disjoint():
    assert set(F.CONFIG_FIELD_LAYERS) & F.NO_CACHE_EFFECT == set()


def test_historical_gaps_are_now_keyed():
    assert F.PUBMED in F.CONFIG_FIELD_LAYERS["pubmed_include_gene_field"]
    assert F.ASSEMBLY in F.CONFIG_FIELD_LAYERS["fuzzy_threshold"]
    assert F.ASSEMBLY in F.CONFIG_FIELD_LAYERS["census_min_cells"]
    assert {F.EXTRACT, F.MERGE} <= F.CONFIG_FIELD_LAYERS["max_tokens"]


def test_scoring_fields_are_in_no_per_gene_key():
    # Scores are computed panel-wide post hoc; weights must never re-assemble.
    for name in ("weight_disease", "weight_degree"):
        assert F.CONFIG_FIELD_LAYERS[name] == {F.SCORING}


def test_config_slice_reads_declared_fields():
    c = PipelineConfig()
    assert set(F.config_slice(c, F.STRING)) == {"string_min_score", "string_limit"}

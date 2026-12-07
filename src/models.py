"""Per-model facts the pipeline needs: price and request behaviour.

One table instead of constants scattered through the code — the run summary
used to price every call at Sonnet 4.6 rates whatever model served it.

Prices are USD per 1M tokens, Anthropic first-party API, from the published
model table (checked 2026-12-06). ``cache_write`` is the 5-minute cache-write
rate. Values marked ``derived`` were not listed and follow Anthropic's usual
ratios (cache read 0.1× input, 5-minute write 1.25× input) — confirm against
the pricing page before relying on them for budgeting.

Behaviour:
  thinks_by_default  omitting ``thinking`` runs adaptive thinking, whose tokens
                     count against ``max_tokens`` (needs headroom)
  effort_levels      accepted ``output_config.effort`` values (empty = none)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("bio_annot.models")

_ALL_EFFORT = ("low", "medium", "high", "xhigh", "max")
_46_EFFORT = ("low", "medium", "high", "max")  # xhigh arrived with Opus 4.7


@dataclass(frozen=True)
class ModelProfile:
    input: float
    output: float
    cache_read: float
    cache_write: float
    thinks_by_default: bool
    effort_levels: tuple[str, ...]
    derived: bool = False  # some prices follow the usual ratios, not a listing


MODELS: dict[str, ModelProfile] = {
    "claude-sonnet-4-6": ModelProfile(3.00, 15.00, 0.30, 3.75, False, _46_EFFORT),
    "claude-sonnet-5-5": ModelProfile(2.00, 10.00, 0.10, 2.50, True, _ALL_EFFORT,
                                      derived=True),
    "claude-opus-5-5": ModelProfile(4.00, 20.00, 0.20, 5.00, True, _ALL_EFFORT,
                                    derived=True),
    # Haiku 5.5 prices are for prompts up to 100K tokens (every call here is).
    "claude-haiku-5-5": ModelProfile(0.10, 0.50, 0.01, 0.125, True, _ALL_EFFORT,
                                     derived=True),
    "claude-fable-5-2": ModelProfile(8.00, 40.00, 0.20, 10.00, True, _ALL_EFFORT),
    "claude-opus-4-8": ModelProfile(5.00, 25.00, 0.50, 6.25, False, _ALL_EFFORT,
                                    derived=True),
    "claude-opus-4-6": ModelProfile(5.00, 25.00, 0.50, 6.25, False, _46_EFFORT,
                                    derived=True),
    "claude-haiku-4-5": ModelProfile(1.00, 5.00, 0.10, 1.25, False, (), derived=True),
}

_warned: set[str] = set()


def profile(model: str) -> ModelProfile | None:
    """The model's profile, or None (logged once) for a model not in the table."""
    found = MODELS.get(model)
    if found is None and model not in _warned:
        _warned.add(model)
        log.warning("Model %r is not in src/models.py: its calls are left unpriced "
                    "and get no thinking headroom or effort setting", model)
    return found


def call_cost(model: str, usage: dict) -> float | None:
    """USD for one call's usage, or None when the model is not in the table."""
    p = profile(model)
    if p is None:
        return None
    return (usage.get("input_tokens", 0) * p.input
            + usage.get("output_tokens", 0) * p.output
            + (usage.get("cache_read_input_tokens") or 0) * p.cache_read
            + (usage.get("cache_creation_input_tokens") or 0) * p.cache_write) / 1e6


def request_settings(model: str, max_tokens: int, effort: str,
                     thinking_headroom: int) -> dict:
    """The model-dependent request fields: ``{"max_tokens", "effort",
    "base_max_tokens"}`` (the last is the configured value, kept so a fallback
    model can apply its own headroom).

    ``effort`` is "" (not sent) unless configured *and* accepted by the model —
    an unsupported level is dropped with a warning rather than failing the
    call with a 400. Models that think by default get ``thinking_headroom``
    added to ``max_tokens`` so thinking can't truncate the structured record.
    Unknown models get the configured values unchanged.
    """
    p = profile(model)
    if p is None:
        return {"max_tokens": max_tokens, "effort": "", "base_max_tokens": max_tokens}
    sent_effort = effort if effort in p.effort_levels else ""
    if effort and not sent_effort:
        log.warning("Effort %r is not supported by %s; not sending it", effort, model)
    return {"max_tokens": max_tokens + (thinking_headroom if p.thinks_by_default else 0),
            "effort": sent_effort, "base_max_tokens": max_tokens}

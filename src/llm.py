"""Shared Anthropic tool-use call helper.

Single home for the forced-tool-use + prompt-caching call pattern that the
extractor and merger both repeat: build a cacheable system block, mark the tool
schema ephemeral, force ``tool_choice``, log token/cache usage, and return the
tool input. Importing this module never requires an API key (the client is built
lazily inside the call).
"""

from __future__ import annotations

import logging

import anthropic

log = logging.getLogger(__name__)

# Models that reject `temperature` outright ("`temperature` is deprecated for
# this model", HTTP 400). Populated at runtime on the first rejection so the
# retry happens once per model per process rather than on every call. Kept as a
# discovered set rather than a hardcoded list so a new model doesn't need a code
# change to work.
_TEMPERATURE_UNSUPPORTED: set[str] = set()


def get_client() -> anthropic.Anthropic:
    """Construct an Anthropic client (resolves ANTHROPIC_API_KEY from env)."""
    return anthropic.Anthropic()


def _is_temperature_rejected(exc: Exception) -> bool:
    """True when a 400 specifically complains about ``temperature``."""
    message = str(exc).lower()
    return "temperature" in message and "deprecated" in message


async def call_tool(
    model: str,
    system_prompt: str,
    messages: list[dict],
    tools: list[dict],
    tool_name: str,
    max_tokens: int = 4096,
    label: str = "",
    temperature: float | None = None,
) -> tuple[dict, dict]:
    """Call Claude with forced tool use and prompt caching.

    The system prompt and every tool schema are marked ``cache_control:
    ephemeral`` so the static prefix is served from the prompt cache across
    calls. ``tool_choice`` forces ``tool_name`` so the model must emit exactly
    one structured tool call. ``temperature`` is forwarded only when set (``None``
    leaves the API default), so a caller can pin it (e.g. the merge uses ``0.0``
    for run-to-run reproducibility) without changing others.

    Some models reject ``temperature`` with a 400 ("deprecated for this model" —
    ``claude-opus-4-8`` does). Rather than fail the call, this drops the parameter
    and retries once, remembering the model so later calls skip it. Those models
    decode deterministically by default, so the pinned-``0.0`` intent is preserved.
    Returns ``(tool_input_dict, usage_dict)``.
    """
    client = get_client()

    def _create(include_temperature: bool):
        extra = ({"temperature": temperature}
                 if include_temperature and temperature is not None else {})
        return client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"}
            }],
            tools=[{**t, "cache_control": {"type": "ephemeral"}}
                   for t in tools],
            tool_choice={"type": "tool", "name": tool_name},
            messages=messages,
            **extra,
        )

    send_temperature = (
        temperature is not None and model not in _TEMPERATURE_UNSUPPORTED
    )
    try:
        response = _create(send_temperature)
    except anthropic.BadRequestError as exc:
        if not send_temperature or not _is_temperature_rejected(exc):
            raise
        _TEMPERATURE_UNSUPPORTED.add(model)
        log.warning(
            "%s rejects temperature (%s); retrying without it and omitting it "
            "for subsequent calls to this model.", model, exc,
        )
        response = _create(False)
    usage = response.usage
    log.info(
        "%s tokens: input=%s output=%s cache_read=%s cache_created=%s",
        label,
        usage.input_tokens,
        usage.output_tokens,
        getattr(usage, "cache_read_input_tokens", 0),
        getattr(usage, "cache_creation_input_tokens", 0),
    )
    tool_block = next(
        (b for b in response.content if b.type == "tool_use"),
        None
    )
    if tool_block is None:
        raise ValueError(
            f"No tool_use block in response for {label}. "
            f"Content types: {[b.type for b in response.content]}"
        )
    return tool_block.input, usage.__dict__

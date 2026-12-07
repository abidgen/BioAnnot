"""Redact credentials from text before it reaches a log (V2 Phase 1C, F6).

The pipeline's HTTP clients put credentials in request URLs (NCBI E-utilities
carry ``api_key=`` and ``email=``), and those URLs reappear in exception
messages (``httpx.HTTPStatusError: ... for url '...'``) that the retry
decorator logs. :class:`RedactingFormatter` is installed on every handler by
``src.utils.setup_logging``, so the *formatted* line — message, exception
traceback and stack info alike — is redacted at the one point where log text
leaves the process.

Redacted: the values of ``api_key`` (also ``api-key``), ``email``, ``token``,
``access_token`` and ``authorization`` (including a ``Bearer``/``Basic``
scheme's credential) in ``name=value``, ``name: value`` and quoted
``'name': 'value'`` forms, plus any Anthropic-style ``sk-ant-…`` key.
:func:`redact` is idempotent: redacting a redacted line changes nothing.
"""

from __future__ import annotations

import logging
import re

REDACTED = "REDACTED"
SECRET_PARAMS = ("api_key", "api-key", "email", "token", "access_token", "authorization")

# The name must not continue a longer word ("max_tokens", "input_tokens" are
# not matched: the separator must follow the name directly), but may follow
# "_" or "-" so NCBI_API_KEY= and x-api-key: are caught.
_PARAM = re.compile(
    r"(?i)(?<![A-Za-z0-9])(api[_-]key|access_token|token|email|authorization)"
    r"(['\"]?\s*[:=]\s*['\"]?)"
    r"((?:bearer|basic)\s+)?"
    r"([^&\s'\",;)\]}<>]+)")
_ANTHROPIC_KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}")


def redact(text: str) -> str:
    """``text`` with every credential value replaced by ``REDACTED``."""
    text = _PARAM.sub(lambda m: f"{m[1]}{m[2]}{m[3] or ''}{REDACTED}", text)
    return _ANTHROPIC_KEY.sub(f"sk-ant-{REDACTED}", text)


def count_secrets(text: str) -> int:
    """How many credential values in ``text`` are not yet redacted."""
    return (sum(1 for m in _PARAM.finditer(text) if m[4] != REDACTED)
            + sum(1 for m in _ANTHROPIC_KEY.finditer(text)))


class RedactingFormatter(logging.Formatter):
    """A ``logging.Formatter`` whose whole output line passes through :func:`redact`."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))

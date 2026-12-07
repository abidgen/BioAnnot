"""Credential redaction at the logging boundary (V2 Phase 1C, F6). Fake credentials only."""

from __future__ import annotations

import logging

import httpx
import pytest

from scripts.redact_logs import redact_file
from src.redact import REDACTED, RedactingFormatter, count_secrets, redact
from src.utils import setup_logging

FAKE_KEY = "0123456789abcdeffake0123456789abcd"
FAKE_EMAIL = "someone@example.invalid"
FAKE_TOKEN = "tok_FAKEFAKEFAKE"
URL = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=MYCN"
       f"&api_key={FAKE_KEY}&email={FAKE_EMAIL.replace('@', '%40')}&retmax=50")
SECRETS = (FAKE_KEY, FAKE_EMAIL, FAKE_EMAIL.replace("@", "%40"), FAKE_TOKEN)


def _clean(text: str) -> bool:
    return not any(s in text for s in SECRETS)


@pytest.mark.parametrize("text", [
    URL,
    f"api_key={FAKE_KEY}", f"API_KEY={FAKE_KEY}", f"NCBI_API_KEY={FAKE_KEY}",
    f"x-api-key: {FAKE_KEY}", f"email={FAKE_EMAIL}", f"NCBI_EMAIL={FAKE_EMAIL}",
    f"token={FAKE_TOKEN}", f"access_token={FAKE_TOKEN}",
    f"Authorization: Bearer {FAKE_TOKEN}", f"authorization=Basic {FAKE_TOKEN}",
    f"{{'api_key': '{FAKE_KEY}', 'email': '{FAKE_EMAIL}'}}",
    f'{{"access_token": "{FAKE_TOKEN}"}}',
])
def test_every_listed_parameter_is_redacted(text):
    out = redact(text)
    assert _clean(out) and REDACTED in out
    assert count_secrets(text) >= 1 and count_secrets(out) == 0


def test_anthropic_style_key_is_redacted():
    assert "FAKEFAKEFAKE" not in redact("key sk-ant-api03-FAKEFAKEFAKEFAKE in text")


def test_only_the_values_change():
    out = redact(URL)
    assert out == URL.replace(FAKE_KEY, REDACTED).replace(
        FAKE_EMAIL.replace("@", "%40"), REDACTED)


@pytest.mark.parametrize("text", [
    "decide(GPC2, pass 1) tokens: input=844 output=150 cache_read=0 cache_created=0",
    "truncated at max_tokens=512", "input_tokens=10 output_tokens=5",
    "Gene MYCN: assembly-cache hit", f"already api_key={REDACTED}&email={REDACTED}",
])
def test_ordinary_lines_and_redacted_lines_are_unchanged(text):
    assert redact(text) == text and count_secrets(text) == 0


def test_redaction_is_idempotent():
    once = redact(URL)
    assert redact(once) == once


def _record(msg, *args, exc_info=None):
    return logging.LogRecord("bio_annot.retry", logging.WARNING, __file__, 1, msg, args,
                             exc_info)


def test_formatter_redacts_message_and_arguments():
    out = RedactingFormatter("%(message)s").format(_record("GET %s", URL))
    assert _clean(out)


def test_formatter_redacts_exception_messages_and_tracebacks():
    request = httpx.Request("GET", URL)
    response = httpx.Response(429, request=request)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        err = exc
        info = (type(exc), exc, exc.__traceback__)
    assert FAKE_KEY in str(err)   # the leak this guards against
    out = RedactingFormatter("%(message)s").format(
        _record("Retrying as it raised %s", err, exc_info=info))
    assert _clean(out) and "Traceback" in out and "429" in out


def test_setup_logging_redacts_file_and_stream_and_quiets_httpx(tmp_path, capsys):
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    levels = {n: logging.getLogger(n).level for n in ("httpx", "httpcore")}
    try:
        setup_logging("INFO", log_dir=tmp_path)
        logging.getLogger("bio_annot.test").warning("failed for url '%s'", URL)
        logging.getLogger("httpx").info("HTTP Request: GET %s", URL)
        for h in root.handlers:
            h.flush()
        text = (tmp_path / "pipeline.log").read_text()
        assert "failed for url" in text and _clean(text)
        assert "HTTP Request" not in text      # routine request URLs are not logged
        assert _clean(capsys.readouterr().out)
    finally:
        for h in root.handlers:
            h.close()
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
        for n, lvl in levels.items():
            logging.getLogger(n).setLevel(lvl)


def test_redact_file_changes_only_secrets(tmp_path):
    lines = ["2026-12-07 | INFO | x | plain line\n",
             f"2026-12-07 | INFO | httpx | HTTP Request: GET {URL} \"HTTP/1.1 200 OK\"\n",
             "2026-12-07 | INFO | src.llm | x tokens: input=1 output=2\n"]
    log = tmp_path / "pipeline.log"
    log.write_text("".join(lines))
    assert redact_file(log, dry_run=True) == 2 and FAKE_KEY in log.read_text()
    assert redact_file(log) == 2
    after = log.read_text().splitlines(keepends=True)
    assert after[0] == lines[0] and after[2] == lines[2]
    assert _clean(after[1]) and after[1] == redact(lines[1])
    assert redact_file(log) == 0       # second pass: nothing left, file untouched

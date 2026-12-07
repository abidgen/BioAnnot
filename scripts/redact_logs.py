"""Redact credentials in existing log files, in place (V2 Phase 1C, F6).

    python scripts/redact_logs.py [--dry-run] FILE [FILE ...]

Applies ``src.redact.redact`` line by line, so only credential values change;
every other byte of the file is kept. Prints the files that changed and how
many values were redacted in each, never the values themselves.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.redact import count_secrets, redact  # noqa: E402


def redact_file(path: Path, dry_run: bool = False) -> int:
    """Number of credential values redacted in ``path`` (0 = left untouched)."""
    data = path.read_bytes()
    text = data.decode("utf-8", errors="surrogateescape")
    found = count_secrets(text)
    if found and not dry_run:
        path.write_bytes(redact(text).encode("utf-8", errors="surrogateescape"))
    return found


def main(argv: list[str]) -> int:
    dry_run = "--dry-run" in argv
    paths = [Path(a) for a in argv if a != "--dry-run"]
    changed = 0
    for path in paths:
        n = redact_file(path, dry_run)
        if n:
            changed += 1
            print(f"{'would redact' if dry_run else 'redacted'} {n:>4} value(s): {path}")
    print(f"{changed} of {len(paths)} file(s) {'need' if dry_run else 'had'} redaction")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

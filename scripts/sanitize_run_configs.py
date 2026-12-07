"""Remove credentials from existing ``run_config.json`` files (V2 Phase 3A remediation).

    python scripts/sanitize_run_configs.py [--apply] [ROOT]      (ROOT defaults to outputs/)

Before the allowlist in ``src/cache/fields.py``, ``run_config.json`` recorded every
config field, including ``ncbi_api_key`` and ``ncbi_email``. This removes those, and
any other credential-like name, from each file's ``config``; every other field is
kept, including ones that no longer exist in ``PipelineConfig``.

Provenance is kept, not rewritten. Each changed file gains a ``sanitization`` block:
- the names removed (never their values) and when
- the SHA-256 of the original file
- the original config hash. That is the method used for the hashes recorded in
  ``docs/experiments/2026-12-phase1.md``: ``stable_hash`` of ``config`` minus
  ``run_dir``. Those recorded hashes covered the credentials, so they cannot be
  recomputed from a sanitized file; this field is where they stay verifiable.
- the same hash over the sanitized config.

Dry run by default. Prints paths and field names, never values. Symlinks and files
resolving outside ROOT are skipped. Idempotent: a sanitized file is left alone.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cache.fields import strip_credentials  # noqa: E402
from src.cache.hashing import stable_hash  # noqa: E402
from src.cache.store import atomic_write_json  # noqa: E402

HASH_METHOD = ("src.cache.hashing.stable_hash (16 hex) of run_config.json 'config' "
               "without 'run_dir' — docs/experiments/2026-12-phase1/verify_config.py:config_hash")


def config_hash(config: dict) -> str:
    return stable_hash({k: v for k, v in sorted(config.items()) if k != "run_dir"})


def run_configs(root: Path) -> list[Path]:
    root = root.resolve()
    out = []
    for path in sorted(root.rglob("run_config.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            path.resolve().relative_to(root)
        except ValueError:
            continue
        out.append(path)
    return out


def sanitize_file(path: Path, apply: bool = False) -> list[str]:
    """Credential field names removed from ``path`` (empty = already clean)."""
    raw = path.read_bytes()
    payload = json.loads(raw)
    config = payload.get("config")
    if not isinstance(config, dict):
        return []
    clean, removed = strip_credentials(config)
    if not removed:
        return []
    if apply:
        payload["config"] = clean
        payload["sanitization"] = {
            "removed_fields": removed,
            "sanitized_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "reason": "credentials are not run provenance; see scripts/sanitize_run_configs.py",
            "original_file_sha256": hashlib.sha256(raw).hexdigest(),
            "config_hash_method": HASH_METHOD,
            "original_config_hash": config_hash(config),
            "sanitized_config_hash": config_hash(clean),
        }
        atomic_write_json(path, payload)
    return removed


def main(argv: list[str]) -> int:
    apply = "--apply" in argv
    args = [a for a in argv if a != "--apply"]
    root = Path(args[0]) if args else Path(__file__).resolve().parents[1] / "outputs"
    paths = run_configs(root)
    changed = 0
    for path in paths:
        removed = sanitize_file(path, apply)
        if removed:
            changed += 1
            print(f"{'sanitized' if apply else 'would sanitize'}: "
                  f"{path.relative_to(root.resolve())}  (fields: {', '.join(removed)})")
    print(f"{changed} of {len(paths)} run_config.json file(s) "
          f"{'sanitized' if apply else 'need sanitizing (dry run; pass --apply)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

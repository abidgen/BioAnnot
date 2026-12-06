"""Stable hashing helpers shared by every cache layer.

Two kinds of identity (plan Step 1b): a *request* identity (what was asked
for) and a *content* identity (what came back). Both use :func:`stable_hash`
over a canonical JSON rendering so dict ordering never changes a key.
Timestamps and transport metadata must be stripped by the caller before
hashing content (see :data:`VOLATILE_KEYS`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# Keys never part of a semantic hash: freshness metadata, not content.
VOLATILE_KEYS = frozenset({"fetched_at", "merged_at", "generated_at", "stored_at"})

_FINGERPRINTS: dict[tuple, str] = {}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash(obj: Any, length: int = 16) -> str:
    """Order-independent SHA-256 of ``obj``'s canonical JSON, truncated."""
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:length]


def strip_volatile(obj: Any) -> Any:
    """Recursively drop :data:`VOLATILE_KEYS` from dicts."""
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


def content_hash(data: Any) -> str:
    """Hash of returned content, ignoring volatile timestamp fields."""
    return stable_hash(strip_volatile(data))


def file_fingerprint(path, select=None) -> str:
    """Short content hash of a file, or ``"absent"``; memoized per (path, mtime, size).

    ``select`` optionally maps the parsed JSON to the slice that matters (e.g.
    only ``pubmed_query_terms``), so volatile fields elsewhere in the file don't
    change the fingerprint. Unreadable/corrupt JSON is treated as absent.
    """
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return "absent"
    memo_key = (str(p), st.st_mtime_ns, st.st_size, select)
    digest = _FINGERPRINTS.get(memo_key)
    if digest is None:
        if select is None:
            digest = hashlib.md5(p.read_bytes()).hexdigest()[:12]
        else:
            try:
                digest = stable_hash(select(json.loads(p.read_text(encoding="utf-8"))), 12)
            except (json.JSONDecodeError, OSError, AttributeError, TypeError):
                return "absent"
        _FINGERPRINTS[memo_key] = digest
    return digest

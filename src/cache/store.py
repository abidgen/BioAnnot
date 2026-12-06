"""One generic on-disk cache store, shared by every layer (plan Step 1b).

Layers differ only in what they key on, not in how they're stored: each
:class:`CacheLayer` is a directory of ``{prefix}_{key}.json`` records written
atomically, with a declared freshness policy and age-based eviction.

Record envelope (every layer)::

    {"schema_version": int, "stored_at": ISO-8601, ...layer payload...}

``schema_version`` is the cache *shape* version — separate from prompt
versioning (``EXTRACT_PROMPT_VERSION``); the two invalidate independently.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("bio_annot.cache")

SCHEMA_VERSION = 1


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat()


def parse_iso(value: str | None) -> _dt.datetime | None:
    try:
        return _dt.datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON via temp file + rename so a partial write never looks complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    """Load a JSON file; a missing/corrupt one is a miss (logged), never a crash."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Cache file %s is unreadable (%s); ignoring it", path, exc)
        return None


@dataclass(frozen=True)
class CacheLayer:
    """A named cache directory with a freshness policy.

    ``ttl_days=None`` means a *frozen snapshot*: once written, a record never
    goes stale by age (only an explicit force or key change replaces it).
    """

    root: Path
    name: str
    ttl_days: float | None = None

    @property
    def dir(self) -> Path:
        return Path(self.root) / self.name

    def path(self, prefix: str, key: str) -> Path:
        return self.dir / f"{prefix}_{key}.json"

    def is_fresh(self, record: dict, now: _dt.datetime | None = None) -> bool:
        if self.ttl_days is None:
            return True
        stored = parse_iso(record.get("stored_at"))
        if stored is None:
            return False
        return (now or utc_now()) - stored <= _dt.timedelta(days=self.ttl_days)

    def read(self, prefix: str, key: str) -> dict | None:
        """Return the record if present, current-schema and fresh; else None."""
        record = read_json(self.path(prefix, key))
        if record is None or record.get("schema_version") != SCHEMA_VERSION:
            return None
        if not self.is_fresh(record):
            log.info("%s/%s_%s is past its %s-day TTL", self.name, prefix, key, self.ttl_days)
            return None
        return record

    def write(self, prefix: str, key: str, payload: dict) -> dict:
        """Stamp ``schema_version``/``stored_at`` onto ``payload`` and store it."""
        record = {"schema_version": SCHEMA_VERSION, "stored_at": utc_now_iso(), **payload}
        atomic_write_json(self.path(prefix, key), record)
        return record

    def prune(self, max_age_days: float, now: _dt.datetime | None = None) -> int:
        """Delete records older than ``max_age_days`` (by ``stored_at``, falling
        back to file mtime). Age-based eviction — not LRU; access time is not
        tracked. Returns the number deleted."""
        if not self.dir.is_dir():
            return 0
        now = now or utc_now()
        cutoff = now - _dt.timedelta(days=max_age_days)
        pruned = 0
        for f in self.dir.glob("*.json"):
            record = read_json(f) or {}
            stored = parse_iso(record.get("stored_at")) or _dt.datetime.fromtimestamp(
                f.stat().st_mtime, _dt.timezone.utc
            )
            if stored < cutoff:
                f.unlink(missing_ok=True)
                pruned += 1
        return pruned

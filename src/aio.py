"""Event-loop-local asyncio primitives.

An ``asyncio.Lock``/``Semaphore`` binds to the loop that first contends on it,
so a module-level instance raises "bound to a different event loop" on a later
``asyncio.run()`` (batch mode and the test suite run several). :func:`loop_local`
gives each running loop its own instance, keyed weakly on the loop object
itself — not ``id(loop)``, which can be reused after a loop is collected.
"""

from __future__ import annotations

import asyncio
import weakref
from typing import Callable, TypeVar

T = TypeVar("T")


def loop_local(factory: Callable[[], T]) -> Callable[[], T]:
    """Return an accessor yielding one ``factory()`` instance per running loop."""
    instances: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, T]" = (
        weakref.WeakKeyDictionary()
    )

    def get() -> T:
        loop = asyncio.get_running_loop()
        inst = instances.get(loop)
        if inst is None:
            inst = instances[loop] = factory()
        return inst

    return get


class RateLimiter:
    """Space calls at least ``1 / rate`` seconds apart (per event loop).

    A shared limiter for an external API's per-second policy — e.g. NCBI's
    3 req/s (10 with an API key) — independent of how many genes or tasks run
    concurrently. The slot is reserved before sleeping, so concurrent waiters
    queue rather than all firing after the same pause.
    """

    def __init__(self, rate_per_second: float):
        self.interval = 1.0 / rate_per_second
        self._next = loop_local(lambda: [0.0])

    async def wait(self) -> None:
        loop = asyncio.get_running_loop()
        slot = self._next()
        now = loop.time()
        start = max(now, slot[0])
        slot[0] = start + self.interval
        if start > now:
            await asyncio.sleep(start - now)

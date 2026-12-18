"""In-memory sliding-window rate limiter, keyed per API key and per client IP.

Good for a single-process demo. For multiple workers/replicas, swap in a shared
store (e.g. Redis); the ``check`` interface can stay the same.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds, 0 when allowed
    scope: str  # "api_key" or "ip"


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: float, scope: str) -> None:
        self.limit = limit
        self.window = window_seconds
        self.scope = scope
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def check(self, identity: str, now: float | None = None) -> RateLimitResult:
        if not self.enabled:
            return RateLimitResult(True, 0, 0, 0, self.scope)
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[identity]
            cutoff = now - self.window
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry = math.ceil(q[0] + self.window - now)
                return RateLimitResult(False, self.limit, 0, max(1, retry), self.scope)
            q.append(now)
            # opportunistic cleanup to bound memory
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
                    del self._hits[k]
            return RateLimitResult(True, self.limit, self.limit - len(q), 0, self.scope)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

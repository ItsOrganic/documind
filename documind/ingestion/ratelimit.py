import asyncio
import time


class RateLimiter:
    """At most `rate` acquisitions per second, spaced evenly (a token bucket of size 1).

    Embedding providers return 429 when hammered; waiting here is cheaper than
    retrying there, and it keeps one busy worker from starving the API's own
    query embeddings on a shared server.
    """

    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / rate if rate > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)

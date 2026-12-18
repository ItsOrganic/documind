"""A small typed wrapper over the Redis Streams commands DocuMind uses.

redis-py returns different shapes for the RESP2 and RESP3 protocols and types them as
wide unions; this module turns every reply into plain `(id, fields)` tuples of str.
Requires a client created with decode_responses=True.
"""

from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError

Message = tuple[str, dict[str, str]]


class Streams:
    def __init__(self, redis: Redis) -> None:
        self._r: Any = redis

    async def add(self, stream: str, fields: dict[str, str], maxlen: int | None = None) -> str:
        """XADD: append an entry; Redis assigns the ID (milliseconds-sequence)."""
        return str(await self._r.xadd(stream, fields, maxlen=maxlen, approximate=maxlen is not None))

    async def ensure_group(self, stream: str, group: str) -> None:
        """XGROUP CREATE ... 0 MKSTREAM: a new group starts at the beginning of the stream."""
        try:
            await self._r.xgroup_create(stream, group, id="0", mkstream=True)
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def read_group(
        self, stream: str, group: str, consumer: str, start: str, count: int, block: int | None
    ) -> list[Message]:
        """XREADGROUP: start=">" for never-delivered messages, "0" for this consumer's pending ones."""
        reply = await self._r.xreadgroup(group, consumer, {stream: start}, count=count, block=block)
        if not reply:
            return []
        entries = reply[stream][0] if isinstance(reply, dict) else reply[0][1]
        # a pending entry deleted from the stream comes back with fields None
        return [(str(mid), dict(fields)) for mid, fields in entries if fields]

    async def autoclaim(
        self, stream: str, group: str, consumer: str, min_idle_ms: int, count: int
    ) -> list[Message]:
        """XAUTOCLAIM: take over entries pending longer than min_idle_ms in other consumers."""
        reply = await self._r.xautoclaim(stream, group, consumer, min_idle_time=min_idle_ms, count=count)
        return [(str(mid), dict(fields)) for mid, fields in reply[1] if fields]

    async def delivery_count(self, stream: str, group: str, message_id: str) -> int:
        """XPENDING: how many times this entry has been delivered (1 on the first try)."""
        pending = await self._r.xpending_range(stream, group, min=message_id, max=message_id, count=1)
        return int(pending[0]["times_delivered"]) if pending else 1

    async def ack(self, stream: str, group: str, message_id: str) -> None:
        """XACK: done; remove the entry from the group's pending list."""
        await self._r.xack(stream, group, message_id)

    async def range(self, stream: str) -> list[Message]:
        """XRANGE - +: every entry, oldest first."""
        return [(str(mid), dict(fields)) for mid, fields in await self._r.xrange(stream) if fields]

    async def delete(self, stream: str, *message_ids: str) -> None:
        if message_ids:
            await self._r.xdel(stream, *message_ids)

    async def pending_count(self, stream: str, group: str) -> int:
        try:
            summary = await self._r.xpending(stream, group)
        except ResponseError:
            return 0
        return int(summary["pending"])

    async def length(self, stream: str) -> int:
        return int(await self._r.xlen(stream))

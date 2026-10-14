from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

Handler = Callable[[bytes], None]


class EventBus(Protocol):
    """At-least-once delivery. A message's offset is committed only after its handler returns,
    so handlers must be idempotent (the Graph Writer is)."""

    def publish(self, topic: str, key: str, value: bytes) -> None: ...

    def flush(self) -> None: ...

    def consume(self, topic: str, group: str, handler: Handler, *, max_messages: int | None = None,
                idle_timeout_s: float = 1.0) -> int: ...

"""In-process bus with Kafka semantics that matter for correctness: keyed partitions,
per-partition ordering, independent consumer groups and committed offsets."""

from __future__ import annotations

import threading
import zlib
from collections import defaultdict

from kp.bus.base import Handler


class MemoryBus:
    def __init__(self, partitions: int = 4) -> None:
        self.partitions = partitions
        self._log: dict[str, list[list[tuple[str, bytes]]]] = defaultdict(
            lambda: [[] for _ in range(self.partitions)])
        self._offsets: dict[tuple[str, str, int], int] = defaultdict(int)
        self._lock = threading.RLock()

    def _partition(self, key: str) -> int:
        return zlib.crc32(key.encode()) % self.partitions

    def publish(self, topic: str, key: str, value: bytes) -> None:
        with self._lock:
            self._log[topic][self._partition(key)].append((key, value))

    def flush(self) -> None:
        return None

    def consume(self, topic: str, group: str, handler: Handler, *, max_messages: int | None = None,
                idle_timeout_s: float = 1.0) -> int:
        processed = 0
        with self._lock:
            parts = self._log[topic]
            progressed = True
            while progressed:
                progressed = False
                for p, messages in enumerate(parts):
                    off_key = (group, topic, p)
                    off = self._offsets[off_key]
                    if off < len(messages):
                        handler(messages[off][1])  # raises -> offset NOT committed (redelivery)
                        self._offsets[off_key] = off + 1
                        processed += 1
                        progressed = True
                        if max_messages is not None and processed >= max_messages:
                            return processed
        return processed

    def lag(self, topic: str, group: str) -> int:
        with self._lock:
            return sum(len(m) - self._offsets[(group, topic, p)] for p, m in enumerate(self._log[topic]))

    def messages(self, topic: str) -> list[bytes]:
        with self._lock:
            return [v for part in self._log[topic] for _, v in part]

"""Kafka / Redpanda adapter (confluent-kafka). Idempotent producer, manual commits after processing."""

from __future__ import annotations

import time

from kp.bus.base import Handler


class KafkaBus:  # pragma: no cover - exercised against docker-compose, not in unit tests
    def __init__(self, bootstrap: str, client_id: str = "kp") -> None:
        from confluent_kafka import Producer

        self._bootstrap = bootstrap
        self._client_id = client_id
        self._producer = Producer({
            "bootstrap.servers": bootstrap,
            "client.id": client_id,
            "enable.idempotence": True,
            "acks": "all",
            "compression.type": "zstd",
            "linger.ms": 20,
        })
        self._consumers: dict[tuple[str, str], object] = {}

    def publish(self, topic: str, key: str, value: bytes) -> None:
        self._producer.produce(topic, key=key.encode(), value=value)
        self._producer.poll(0)

    def flush(self) -> None:
        self._producer.flush(30)

    def _consumer(self, topic: str, group: str):
        from confluent_kafka import Consumer

        k = (topic, group)
        if k not in self._consumers:
            c = Consumer({
                "bootstrap.servers": self._bootstrap,
                "group.id": group,
                "client.id": f"{self._client_id}-{group}",
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
            })
            c.subscribe([topic])
            self._consumers[k] = c
        return self._consumers[k]

    def consume(self, topic: str, group: str, handler: Handler, *, max_messages: int | None = None,
                idle_timeout_s: float = 1.0) -> int:
        c = self._consumer(topic, group)
        processed = 0
        last_msg = time.monotonic()
        while max_messages is None or processed < max_messages:
            msg = c.poll(0.25)
            if msg is None:
                if time.monotonic() - last_msg > idle_timeout_s:
                    break
                continue
            if msg.error():
                raise RuntimeError(str(msg.error()))
            handler(msg.value())
            c.commit(message=msg, asynchronous=False)
            processed += 1
            last_msg = time.monotonic()
        return processed

    def close(self) -> None:
        for c in self._consumers.values():
            c.close()
        self.flush()

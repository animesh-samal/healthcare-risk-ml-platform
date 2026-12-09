"""Message transport: Kafka in production, an in-process bus when no broker is available.

Both carry JSON-encoded bytes with a key, so serialisation cost is included in the measured latency either way.
    InProcessBus   queue.Queue per topic; a producer thread and the detector share one process (default, no broker)
    KafkaBus       kafka-python client against a real broker: --bootstrap localhost:9092 (see README for a one-node
                   KRaft broker). Topic keys are user ids; see README "Scaling" for why per-IP state needs repartitioning.
"""
from __future__ import annotations

import json
import queue
import time

EOS = b"__end_of_stream__"


def encode(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), default=str).encode()


def decode(b: bytes):
    return json.loads(b)


class InProcessBus:
    def __init__(self, maxsize: int = 200_000):
        self.topics: dict[str, queue.Queue] = {}
        self.maxsize = maxsize

    def _q(self, topic):
        return self.topics.setdefault(topic, queue.Queue(self.maxsize))

    def send(self, topic: str, key: str | None, value: bytes):
        self._q(topic).put(value)

    def flush(self):
        pass

    def poll(self, topic: str, max_records: int = 500, timeout_ms: int = 20) -> list[bytes]:
        q = self._q(topic)
        out = []
        try:
            out.append(q.get(timeout=timeout_ms / 1000))
        except queue.Empty:
            return out
        while len(out) < max_records:
            try:
                out.append(q.get_nowait())
            except queue.Empty:
                break
        return out

    def close(self):
        pass


class KafkaBus:
    """Thin wrapper over kafka-python. Not exercised in the cloud build (no broker could be started there)."""

    def __init__(self, bootstrap: str, group_id: str = "threat-detector", consume_topics: tuple = ()):
        from kafka import KafkaConsumer, KafkaProducer
        self.producer = KafkaProducer(bootstrap_servers=bootstrap, linger_ms=5, acks=1, compression_type=None)
        self.consumer = None
        if consume_topics:
            self.consumer = KafkaConsumer(*consume_topics, bootstrap_servers=bootstrap, group_id=group_id,
                                          auto_offset_reset="earliest", enable_auto_commit=True,
                                          max_poll_records=500, fetch_max_wait_ms=20)

    def send(self, topic, key, value):
        self.producer.send(topic, key=key.encode() if key else None, value=value)

    def flush(self):
        self.producer.flush()

    def poll(self, topic, max_records=500, timeout_ms=20):
        recs = self.consumer.poll(timeout_ms=timeout_ms, max_records=max_records)
        return [r.value for batch in recs.values() for r in batch]

    def close(self):
        self.producer.flush()
        self.producer.close()
        if self.consumer:
            self.consumer.close()


def now_ns() -> int:
    return time.time_ns()

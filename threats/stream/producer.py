"""Replay stored events onto the `portal-events` topic at a target rate (simulates live portal traffic).

Ground-truth labels are NOT sent: the stream carries only what a real portal would log. Each message is stamped
with `_produced_ns` (wall clock) so the detector can measure end-to-end latency.

    python -m threats.stream.producer --bootstrap localhost:9092 --rate 5000 --from-day 10
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from threats import config as C
from threats.stream.transport import EOS, encode, now_ns

TOPIC_EVENTS, TOPIC_ALERTS = "portal-events", "threat-alerts"


def load_replay(from_day: int, to_day: int | None = None, limit: int | None = None) -> pd.DataFrame:
    ev = pd.read_parquet(C.EVENTS_PATH)
    t0 = int(pd.Timestamp(C.START).value // 1_000_000)
    day = (ev.ts - t0) // 86_400_000
    m = day >= from_day
    if to_day is not None:
        m &= day < to_day
    ev = ev[m]
    return ev.head(limit) if limit else ev


def produce(bus, events: pd.DataFrame, rate: float = 0.0, topic: str = TOPIC_EVENTS):
    """rate = events/second (0 = as fast as possible). Paced in 10 ms slices so bursts stay realistic."""
    cols = list(events.columns)
    start = time.perf_counter()
    for i, row in enumerate(events.itertuples(index=False, name=None)):
        if rate and i % 50 == 0:
            ahead = i / rate - (time.perf_counter() - start)
            if ahead > 0:
                time.sleep(ahead)
        e = {k: (None if isinstance(v, float) and v != v else v) for k, v in zip(cols, row)}
        e["_produced_ns"] = now_ns()
        bus.send(topic, e["user_id"], encode(e))
    bus.send(topic, None, EOS)
    bus.flush()
    return len(events), time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", required=True)
    ap.add_argument("--rate", type=float, default=5000)
    ap.add_argument("--from-day", type=int, default=C.TRAIN_DAYS + C.VALID_DAYS)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from threats.stream.transport import KafkaBus
    bus = KafkaBus(a.bootstrap)
    n, secs = produce(bus, load_replay(a.from_day, limit=a.limit), a.rate)
    bus.close()
    print(f"produced {n:,} events in {secs:.1f}s ({n / secs:,.0f}/s)")


if __name__ == "__main__":
    main()

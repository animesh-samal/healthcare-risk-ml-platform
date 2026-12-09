"""Replay the stored event stream through the streaming featurizer to build the offline training table."""
from __future__ import annotations

import json
import time

import pandas as pd

from threats import config as C
from threats.features import FEATURES, featurize_frame


def main():
    ev = pd.read_parquet(C.EVENTS_PATH)
    ref = json.loads(C.REFERENCE_PATH.read_text())
    t = time.perf_counter()
    X = featurize_frame(ev, ref, progress_every=250_000)
    dt = time.perf_counter() - t
    out = pd.DataFrame(X, columns=FEATURES)
    out.insert(0, "event_id", ev.event_id.values)
    out.insert(1, "ts", ev.ts.values)
    out.to_parquet(C.FEATURES_PATH, index=False)
    print(f"featurized {len(ev):,} events in {dt:.1f}s ({len(ev) / dt:,.0f} events/s single-threaded)")


if __name__ == "__main__":
    main()

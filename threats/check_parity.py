"""Train/serve parity: scores produced live by the stream detector must equal offline scores for the same events
(same featurizer code, same models). Run after `python -m threats.stream.detector` over the test window."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from threats import config as C
from threats.detection import Detector


def main():
    live = pd.read_parquet(C.OUTPUT_DIR / "stream_scores.parquet")
    X = pd.read_parquet(C.FEATURES_PATH)
    X = X[X.event_id.isin(set(live.event_id))].reset_index(drop=True)
    off = Detector(joblib.load(C.ARTIFACT_DIR / "stream_models.joblib")).score(X)
    m = live.merge(pd.DataFrame({"event_id": X.event_id, "p_offline": off.p_attack}), on="event_id")
    diff = np.abs(m.p_attack - m.p_offline)
    print(f"events compared: {len(m):,}  max |live - offline| p_attack: {diff.max():.2e}  "
          f"share within 1e-6: {(diff < 1e-6).mean():.4%}")
    assert diff.max() < 1e-4, "train/serve skew"


if __name__ == "__main__":
    main()

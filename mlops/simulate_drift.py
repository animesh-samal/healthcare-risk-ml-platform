"""DEMO ONLY: write a shifted copy of the feature table so drift monitoring and the retraining trigger
have something to catch. There is only one real snapshot (index date 2026-07-01), so "next month's
population" is simulated: older members, 25% higher costs, more utilization, more missing labs.

    python -m mlops.simulate_drift            -> mlops/outputs/sim/member_features_shifted.csv
"""
from __future__ import annotations

import numpy as np

from mlops import config, data


def main(seed: int = 7):
    rng = np.random.default_rng(seed)
    df = data.load_features().copy()
    df["age"] = df["age"] + 4
    for c in [c for c in df.columns if c.endswith(("_paid_6mo", "_paid_12mo")) or c.startswith("total_allowed")]:
        df[c] = (df[c] * 1.25).round(2)
    for c in ["ed_visits_6mo", "ed_visits_12mo", "op_visits_6mo", "op_visits_12mo", "unique_providers_12mo"]:
        df[c] = df[c] + rng.poisson(1.0, len(df))
    df["vital_heart_rate"] = df["vital_heart_rate"] + 6
    lab_vals = [c for c in df.columns if c.startswith("lab_") and c.endswith("_value")]
    drop = rng.random(len(df)) < 0.25
    df.loc[drop, lab_vals] = np.nan
    out = config.OUTPUT_DIR / "sim" / "member_features_shifted.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()

"""Batch inference with the saved champion models (no retraining).

    python models/predict.py --date 2026-07-01 --out /tmp/scores.parquet

Recomputes features as of --date with cohort.features_at, loads each target's champion from
output/artifacts/<target>/ and writes one row per member with *_prob / *_pred columns.
readmit_30d is scored for members discharged in the 30 days before --date (features as of their discharge).
`load_champion` / `score_frame` are the functions an MLflow pyfunc wrapper or Databricks job should call.
"""
import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                     # noqa: E402
from cohort import discharges, features_at, load_tables  # noqa: E402


def load_champion(target):
    art = C.ARTIFACT_DIR / target
    info = json.loads((art / "model_info.json").read_text())
    if info["champion"] == "lightgbm":
        model = lgb.Booster(model_file=str(art / "lightgbm.txt"))
    else:
        model = xgb.Booster()
        model.load_model(str(art / "xgboost.json"))
    cal = joblib.load(art / "calibrator.joblib") if (art / "calibrator.joblib").exists() else None
    return info, model, cal


def score_frame(target, df, champion=None):
    info, model, cal = champion or load_champion(target)
    X = df[info["features"]].copy()
    for c, cats in info["categories"].items():
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    num = [c for c in info["features"] if c not in info["categories"]]
    X[num] = X[num].astype(float)
    n = info["best_iteration"]
    if info["champion"] == "lightgbm":
        p = model.predict(X, num_iteration=n)
    else:
        p = model.predict(xgb.DMatrix(X, enable_categorical=True), iteration_range=(0, n + 1))
    if isinstance(cal, dict):
        return p * cal["scale"]
    if cal is not None:
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return cal.predict_proba(np.log(q / (1 - q)).reshape(-1, 1))[:, 1]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=str(C.SCORING_DATE.date()))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = pd.Timestamp(a.date)
    t = load_tables()
    snap = features_at(t, idx)
    out = snap[["member_id", "index_date"]].copy()
    for target, (cohort, _, task) in C.TARGETS.items():
        if target == "readmit_30d":
            ep = discharges(t)
            ep = ep[(ep.end < idx) & (ep.end >= idx - timedelta(days=30)) & (ep.discharge_status != "02")]
            ep = ep.sort_values("end").groupby("member_id").last().reset_index()
            if len(ep):
                rd = pd.concat([features_at(t, e + timedelta(days=1), g.member_id) for e, g in ep.groupby("end")])
                out = out.merge(pd.DataFrame({"member_id": rd.member_id, "readmit_30d_prob": score_frame(target, rd)}),
                                on="member_id", how="left")
            continue
        out[f"{target}_{'prob' if task == 'binary' else 'pred'}"] = score_frame(target, snap)
    out.to_parquet(a.out, index=False)
    print(f"scored {len(out):,} members as of {idx.date()} -> {a.out}")


if __name__ == "__main__":
    main()

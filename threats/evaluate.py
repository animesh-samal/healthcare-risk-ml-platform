"""Evaluation helpers: event-level, alert-level (after dedup) and campaign-level (time to detect)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score


def event_metrics(truth: pd.DataFrame, scored: pd.DataFrame) -> dict:
    y = (truth.label != "benign").to_numpy()
    m = {"n_events": int(len(y)), "n_attack_events": int(y.sum()),
         "clf_auprc": float(average_precision_score(y, scored.p_attack)),
         "clf_auroc": float(roc_auc_score(y, scored.p_attack)),
         "iforest_auprc": float(average_precision_score(y, scored.anomaly)),
         "iforest_auroc": float(roc_auc_score(y, scored.anomaly))}
    for name, col in (("rules", "rule_hit"), ("clf", "clf_hit"), ("iforest", "anomaly_hit"), ("combined", "alert")):
        p = scored[col].to_numpy()
        m[f"{name}_precision"] = float(precision_score(y, p, zero_division=0))
        m[f"{name}_recall"] = float(recall_score(y, p, zero_division=0))
    return m


def per_type_recall(truth: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([truth[["label"]].reset_index(drop=True), scored[["rule_hit", "clf_hit", "anomaly_hit", "alert"]].reset_index(drop=True)], axis=1)
    df = df[df.label != "benign"]
    g = df.groupby("label")
    r = g[["rule_hit", "clf_hit", "anomaly_hit", "alert"]].mean().rename(columns=lambda c: c.replace("_hit", "") + "_recall")
    r.insert(0, "events", g.size())
    return r.round(3)


def campaign_metrics(truth: pd.DataFrame, alert_mask: np.ndarray, campaigns: pd.DataFrame) -> pd.DataFrame:
    df = truth.assign(alert=alert_mask)
    df = df[df.campaign_id.notna()]
    rows = []
    for cid, g in df.groupby("campaign_id"):
        start = g.ts.min()
        hits = g.loc[g.alert, "ts"]
        rows.append(dict(campaign_id=cid, events=len(g), detected=bool(len(hits)),
                         minutes_to_detect=float((hits.min() - start) / 60_000) if len(hits) else np.nan,
                         events_before_detect=int((g.ts < hits.min()).sum()) if len(hits) else len(g)))
    out = pd.DataFrame(rows).merge(campaigns[["campaign_id", "attack_type"]], on="campaign_id")
    return out


def campaign_summary(c: pd.DataFrame) -> pd.DataFrame:
    return c.groupby("attack_type").agg(campaigns=("campaign_id", "size"), detected=("detected", "sum"),
                                        median_min_to_detect=("minutes_to_detect", "median"),
                                        max_min_to_detect=("minutes_to_detect", "max")).round(2)

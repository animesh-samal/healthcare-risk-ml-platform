"""Evaluation metrics: discrimination, calibration, precision@top-k, cost accuracy, subgroup slices."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error,
                             mean_tweedie_deviance, r2_score, roc_auc_score)

from config import TOP_K


def _top_mask(score, k):
    n = max(1, int(round(k * len(score))))
    order = np.argsort(-np.asarray(score), kind="stable")
    m = np.zeros(len(score), bool)
    m[order[:n]] = True
    return m


def calibration_table(y, p, bins=10):
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    tab = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index()
    return tab


def expected_calibration_error(y, p, bins=10):
    tab = calibration_table(y, p, bins)
    return float((tab.n * (tab.mean_pred - tab.obs_rate).abs()).sum() / tab.n.sum())


def bootstrap_ci(y, p, fn, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def binary_metrics(y, p, k=TOP_K, ci=True):
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    top = _top_mask(p, k)
    prev = y.mean()
    out = {
        "n": int(len(y)), "positives": int(y.sum()), "prevalence": float(prev),
        "auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
        "mean_pred": float(p.mean()),
        f"precision_at_top{int(k * 100)}pct": float(y[top].mean()),
        f"recall_at_top{int(k * 100)}pct": float(y[top].sum() / max(1, y.sum())),
        f"lift_at_top{int(k * 100)}pct": float(y[top].mean() / prev) if prev > 0 else None,
    }
    if ci:
        out["auroc_ci95"] = bootstrap_ci(y, p, roc_auc_score)
        out["auprc_ci95"] = bootstrap_ci(y, p, average_precision_score)
    return out


def gini(y, pred):
    """Normalised Gini of the cost ranking (1 = perfect ordering, 0 = random)."""
    def g(a, s):
        o = np.argsort(-s, kind="stable")
        cum = np.cumsum(a[o]) / a.sum()
        return cum.sum() / len(a) - (len(a) + 1) / (2 * len(a))
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return float(g(y, pred) / g(y, y))


def cost_metrics(y, pred, k=TOP_K, power=1.5):
    y, pred = np.asarray(y, float), np.clip(np.asarray(pred, float), 1e-6, None)
    top = _top_mask(pred, k)
    true_top = _top_mask(y, k)
    return {
        "n": int(len(y)), "mean_actual": float(y.mean()), "mean_pred": float(pred.mean()),
        "tweedie_deviance": float(mean_tweedie_deviance(y, pred, power=power)),
        "mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)), "gini_normalised": gini(y, pred),
        f"cost_capture_top{int(k * 100)}pct": float(y[top].sum() / y.sum()),
        f"high_cost_recall_top{int(k * 100)}pct": float((top & true_top).sum() / true_top.sum()),
    }


def subgroup_auroc(df, y_col, p_col, groups=("gender", "ethnicity")):
    rows = []
    for g in groups:
        for val, d in df.groupby(g):
            if d[y_col].nunique() == 2 and d[y_col].sum() >= 5:
                rows.append({"group": g, "value": val, "n": len(d), "positives": int(d[y_col].sum()),
                             "auroc": float(roc_auc_score(d[y_col], d[p_col])), "mean_pred": float(d[p_col].mean()),
                             "obs_rate": float(d[y_col].mean())})
    return rows

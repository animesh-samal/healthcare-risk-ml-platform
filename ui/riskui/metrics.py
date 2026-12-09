"""Evaluation metrics in plain numpy (no scikit-learn dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = ~(np.isnan(y) | np.isnan(p))
    return y[m], p[m]


def auroc(y, p) -> float:
    y, p = _clean(y, p)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()  # average ranks handle ties
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(y, p):
    y, p = _clean(y, p)
    o = np.argsort(-p)
    y = y[o]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]]


def pr_curve(y, p):
    y, p = _clean(y, p)
    o = np.argsort(-p)
    y = y[o]
    tps = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    return tps / tps[-1], tps / k


def average_precision(y, p) -> float:
    y, p = _clean(y, p)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-p)
    ys = y[o]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / ys.sum())


def precision_at(y, p, frac: float) -> float:
    y, p = _clean(y, p)
    k = max(1, int(round(len(y) * frac)))
    return float(y[np.argsort(-p)[:k]].mean())


def brier(y, p) -> float:
    y, p = _clean(y, p)
    return float(np.mean((p - y) ** 2))


def calibration_deciles(y, p, bins: int = 10) -> pd.DataFrame:
    y, p = _clean(y, p)
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    return (pd.DataFrame({"bin": q + 1, "pred": p, "obs": y})
            .groupby("bin").agg(predicted=("pred", "mean"), observed=("obs", "mean"), n=("obs", "size"))
            .reset_index())


def capture_at(y, p, frac: float) -> float:
    """Share of the total outcome (e.g. dollars) held by the top `frac` of predictions."""
    y, p = _clean(y, p)
    k = max(1, int(round(len(y) * frac)))
    return float(y[np.argsort(-p)[:k]].sum() / y.sum())


def gini(y, p) -> float:
    """Normalized Gini of predicted ranking for a continuous outcome."""
    y, p = _clean(y, p)

    def g(order):
        s = y[order]
        cum = np.cumsum(s) / s.sum()
        return cum.sum() / len(s) - (len(s) + 1) / (2 * len(s))
    return float(g(np.argsort(-p)) / g(np.argsort(-y)))

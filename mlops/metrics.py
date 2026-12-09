"""Performance, fairness and drift metrics shared by training, promotion and monitoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

# Fairness gate (assumption: tune with the clinical/compliance owners). Applied only to groups with enough data.
FAIRNESS_MIN_N, FAIRNESS_MIN_POS = 100, 10
MAX_TPR_GAP = 0.15          # equal-opportunity difference at the outreach threshold
MAX_AUROC_GAP = 0.08
MIN_SELECTION_RATIO = 0.50  # min/max group selection rate. Informational: true risk differs by group, so not gated.


# ---- performance --------------------------------------------------------------------------------
def classification_metrics(y, p, top_k_frac=0.05) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(round(len(p) * top_k_frac)))
    top = np.argsort(-p)[:k]
    prec_k = y[top].mean()
    return {
        "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "precision_at_k": prec_k, "recall_at_k": y[top].sum() / max(y.sum(), 1),
        "lift_at_k": prec_k / max(y.mean(), 1e-9), "ece": expected_calibration_error(y, p),
        "prevalence": y.mean(), "mean_pred": p.mean(),
    }


def regression_metrics(y, p, top_k_frac=0.05) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    k = max(1, int(round(len(p) * top_k_frac)))
    top = np.argsort(-p)[:k]
    return {"rmse": rmse, "neg_rmse": -rmse, "mae": mean_absolute_error(y, p), "r2": r2_score(y, p),
            "spearman": pd.Series(y).corr(pd.Series(p), method="spearman"),
            "cost_capture_at_k": y[top].sum() / max(y.sum(), 1e-9), "mean_pred": p.mean(), "mean_actual": y.mean()}


def expected_calibration_error(y, p, bins=10) -> float:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((d.n * (d.y - d.p).abs()).sum() / d.n.sum())


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return (pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin")
            .agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index())


# ---- fairness -----------------------------------------------------------------------------------
def fairness_report(df: pd.DataFrame, group_col: str, y_col: str, p_col: str, threshold: float,
                    kind="classification") -> tuple[pd.DataFrame, dict]:
    rows = []
    for g, d in df.groupby(group_col, dropna=False):
        y, p = d[y_col].to_numpy(), d[p_col].to_numpy()
        r = {"attribute": group_col, "group": str(g), "n": len(d), "mean_pred": p.mean()}
        if kind == "classification":
            sel = p >= threshold
            pos = int(y.sum())
            r.update(positives=pos, prevalence=y.mean(), selection_rate=sel.mean(),
                     tpr=(sel & (y == 1)).sum() / pos if pos else np.nan,
                     ppv=y[sel].mean() if sel.any() else np.nan,
                     auroc=roc_auc_score(y, p) if 0 < pos < len(y) else np.nan,
                     calibration_ratio=p.mean() / y.mean() if pos else np.nan,
                     sufficient=len(d) >= FAIRNESS_MIN_N and pos >= FAIRNESS_MIN_POS)
        else:
            r.update(mean_actual=y.mean(), mae=np.abs(y - p).mean(), calibration_ratio=p.mean() / max(y.mean(), 1e-9),
                     sufficient=len(d) >= FAIRNESS_MIN_N)
        rows.append(r)
    t = pd.DataFrame(rows)
    ok = t[t.sufficient]
    summary = {"groups_evaluated": int(len(ok)), "groups_skipped_small": int((~t.sufficient).sum())}
    if kind == "classification" and len(ok) >= 2:
        summary.update(tpr_gap=float(ok.tpr.max() - ok.tpr.min()),
                       auroc_gap=float(ok.auroc.max() - ok.auroc.min()),
                       selection_rate_ratio=float(ok.selection_rate.min() / max(ok.selection_rate.max(), 1e-9)),
                       calibration_ratio_range=float(ok.calibration_ratio.max() - ok.calibration_ratio.min()))
        summary["passed"] = bool(summary["tpr_gap"] <= MAX_TPR_GAP and summary["auroc_gap"] <= MAX_AUROC_GAP)
    elif kind == "regression" and len(ok) >= 2:
        summary.update(calibration_ratio_range=float(ok.calibration_ratio.max() - ok.calibration_ratio.min()))
        summary["passed"] = bool(summary["calibration_ratio_range"] <= 0.30)
    else:
        summary["passed"] = True    # nothing large enough to compare
    return t, summary


# ---- drift --------------------------------------------------------------------------------------
def psi(expected, actual, bins=10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate, >0.25 major shift.
    Numeric: quantile bins from the reference; missing values get their own bin. Categorical: by level."""
    e, a = pd.Series(expected), pd.Series(actual)
    if e.dtype == object or str(e.dtype) in ("category", "string", "str") or e.nunique(dropna=True) <= 2:
        cats = sorted(set(e.dropna().astype(str)) | set(a.dropna().astype(str))) + ["__missing__"]
        ef = e.astype(str).where(e.notna(), "__missing__").value_counts(normalize=True).reindex(cats, fill_value=0)
        af = a.astype(str).where(a.notna(), "__missing__").value_counts(normalize=True).reindex(cats, fill_value=0)
    else:
        e_num, a_num = pd.to_numeric(e, errors="coerce"), pd.to_numeric(a, errors="coerce")
        edges = np.unique(np.nanquantile(e_num.dropna(), np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([-np.inf, np.inf])
        edges[0], edges[-1] = -np.inf, np.inf
        def frac(s):
            c = pd.cut(s, edges, include_lowest=True).value_counts(normalize=False).sort_index().to_numpy()
            return np.append(c, s.isna().sum()) / max(len(s), 1)
        ef, af = frac(e_num), frac(a_num)
    ef, af = np.clip(np.asarray(ef, float), 1e-4, None), np.clip(np.asarray(af, float), 1e-4, None)
    return float(np.sum((af - ef) * np.log(af / ef)))

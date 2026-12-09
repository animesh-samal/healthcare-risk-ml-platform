"""Score provider: the single interface between the dashboard and the models.

`get_bundle()` returns a ScoreBundle. It reads real model outputs when they exist and
falls back to a transparent placeholder model otherwise. Pages never compute scores.

Real outputs (written by the models workstream), searched in models/output/ then models/:
  scores.{parquet,csv}   one row per member: member_id, <target>_prob | <target>_pred, optional
                         model_name, model_version, split, observed labels named <target>
  drivers.{parquet,csv}  long: member_id, target, feature, feature_value, shap_value [, rank]
  metrics.json           optional, test-set metrics per target (shown as-is on the performance page)

Placeholder (until then): L2 logistic regressions for 90-day admission and ED visit and a Poisson
(log-link) regression on 90-day paid dollars, on ~15 interpretable features, scored out-of-fold (5 folds) so
each member's score comes from a model that never saw their label. Drivers are exact linear
SHAP values: coef_j * (x_ij - mean_j) on the model's link scale. Coefficients are kept
non-negative (features with a negative weight are dropped and the model refit).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import data

# Known targets, in display order. Any <name>_prob / <name>_pred column not listed is still shown.
TARGET_META = {
    "readmit_30d": ("30-day readmission", "prob"),
    "ip_admit_90d": ("90-day inpatient admission", "prob"),
    "ed_visit_90d": ("90-day ED visit", "prob"),
    "cost_12mo": ("12-month cost", "cost"),
    "cost_90d": ("90-day cost", "cost"),
}
SHORT_LABELS = {
    "readmit_30d": "Readmit 30d", "ip_admit_90d": "Admit 90d", "ed_visit_90d": "ED 90d",
    "cost_12mo": "Cost 12mo", "cost_90d": "Cost 90d",
}


@dataclass
class Target:
    name: str          # e.g. ip_admit_90d
    label: str         # human label
    kind: str          # "prob" or "cost"
    score_col: str     # column in scores
    label_col: str | None  # observed outcome column in scores, if any

    @property
    def short(self) -> str:
        return SHORT_LABELS.get(self.name, self.label)


@dataclass
class ScoreBundle:
    scores: pd.DataFrame
    drivers: pd.DataFrame
    targets: list[Target]
    source: str                      # "model" or "placeholder"
    model_desc: str
    metrics: dict = field(default_factory=dict)
    # Long evaluation frame: target, model, member_id, y_true, y_pred (held-out rows only).
    evals: pd.DataFrame = field(default_factory=pd.DataFrame)
    champions: dict = field(default_factory=dict)   # target -> model name in `evals`
    version: str = "v1"

    def target(self, name: str) -> "Target":
        return next(t for t in self.targets if t.name == name)

    @property
    def prob_targets(self) -> list[Target]:
        return [t for t in self.targets if t.kind == "prob"]


# ---------------------------------------------------------------- real model outputs
def _find_model_dir(version: str) -> Path | None:
    cands = [data.model_dir(version)] + ([data.MODELS_DIR] if version == "v1" else [])
    for d in cands:
        if (d / "scores.parquet").exists() or (d / "scores.csv").exists():
            return d
    return None


def _targets_from_scores(scores: pd.DataFrame) -> list[Target]:
    found = {}
    for c in scores.columns:
        for suffix, kind in (("_prob", "prob"), ("_pred", "cost")):
            if c.endswith(suffix):
                name = c[: -len(suffix)]
                label, k = TARGET_META.get(name, (name.replace("_", " "), kind))
                found[name] = Target(name, label, k, c, name if name in scores.columns else None)
    order = list(TARGET_META)
    return sorted(found.values(), key=lambda t: order.index(t.name) if t.name in order else 99)


def _load_model_bundle(d: Path, version: str) -> ScoreBundle:
    scores = data.read_table(d / "scores")
    drivers = data.read_table(d / "drivers")
    if drivers is None:
        drivers = pd.DataFrame(columns=["member_id", "target", "feature", "feature_value", "shap_value"])
    metrics = {}
    if (d / "metrics.json").exists():
        metrics = json.loads((d / "metrics.json").read_text())
    targets = _targets_from_scores(scores)
    # Pull observed labels we know about from labels.csv when the scores file lacks them.
    lab = data.load_labels(version)
    lab = pd.DataFrame(columns=["member_id"]) if lab is None else lab.rename(columns={"ip_admit_next_90d": "ip_admit_90d",
                                             "ed_visit_next_90d": "ed_visit_90d",
                                             "total_paid_next_90d": "cost_90d"})
    for t in targets:
        if t.label_col is None and t.name in lab.columns:
            scores = scores.merge(lab[["member_id", t.name]], on="member_id", how="left")
            t.label_col = t.name
    evals = data.read_table(d / "test_predictions")
    evals = evals if evals is not None else pd.DataFrame()
    champions = {}
    for t in targets:
        champ = (metrics.get(t.name) or {}).get("champion")
        if champ and len(evals):
            avail = set(evals.loc[evals["target"] == t.name, "model"])
            champ = f"{champ}_calibrated" if f"{champ}_calibrated" in avail else champ
        champions[t.name] = champ
    desc = f"Data {version} · " + _describe_models(scores)
    return ScoreBundle(scores, drivers, targets, "model", desc, metrics, evals, champions, version)


def _describe_models(scores: pd.DataFrame) -> str:
    """'readmit_30d=xgboost;ip_admit_90d=xgboost' + version -> '30-day readmission: xgboost, … (v1)'."""
    if "model_name" not in scores:
        return "model outputs"
    name = str(scores["model_name"].dropna().iloc[0]) if scores["model_name"].notna().any() else ""
    parts = []
    for chunk in name.split(";"):
        if "=" in chunk:
            tgt, mdl = chunk.split("=", 1)
            parts.append(f"{TARGET_META.get(tgt, (tgt,))[0]}: {mdl}")
        elif chunk:
            parts.append(chunk)
    ver = scores["model_version"].dropna().iloc[0] if "model_version" in scores and scores["model_version"].notna().any() else None
    return "; ".join(parts) + (f" (model {ver})" if ver else "")


# ---------------------------------------------------------------- placeholder model
PLACEHOLDER_FEATURES = [
    "lace_total", "hospital_total", "prior_admits_12mo", "ip_admits_12mo", "ed_visits_6mo",
    "ed_visits_12mo", "charlson_raw_score", "claims_hcc_count", "hcc_risk_score", "age",
    "recent_discharge_30d", "lab_albumin_abnormal", "lab_hemoglobin_abnormal",
    "log_total_paid_12mo", "avg_prob_non_emergent", "unique_providers_12mo",
]


def _design(feat: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=feat.index)
    for c in PLACEHOLDER_FEATURES:
        if c == "recent_discharge_30d":
            X[c] = (feat["days_since_last_ip_discharge"] <= 30).astype(float)
        elif c == "log_total_paid_12mo":
            X[c] = np.log1p(feat["total_paid_12mo"].fillna(0))
        else:
            X[c] = feat[c].astype(float)
    return X.fillna(X.median())


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Newton-Raphson L2 logistic regression; X has an intercept column first."""
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _fit_poisson(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100) -> np.ndarray:
    """Newton L2 Poisson (log-link) regression on dollars: a quasi-likelihood stand-in for Tweedie."""
    scale = y.mean()
    ys = y / scale
    w = np.zeros(X.shape[1])
    w[0] = 0.0
    reg = np.full(X.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        mu = np.exp(np.clip(X @ w, -20, 20))
        g = X.T @ (mu - ys) + reg * w
        H = (X * mu[:, None]).T @ X + np.diag(reg)
        step = np.linalg.solve(H, g)
        w -= 0.5 * step if np.abs(step).max() > 2 else step
        if np.abs(step).max() < 1e-8:
            break
    w[0] += np.log(scale)
    return w


def _fit_nonneg(fit, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Refit without features whose coefficient comes out negative, until all are >= 0.

    Every placeholder feature is clinically risk-increasing, so a negative weight is a
    collinearity artifact that would show care managers a nonsensical "driver"."""
    keep = np.ones(X.shape[1], bool)
    while True:
        w = np.zeros(X.shape[1])
        w[keep] = fit(X[:, keep], y)
        neg = keep & (w < 0)
        neg[0] = False  # intercept
        if not neg.any():
            return w
        keep &= ~neg


def _placeholder_bundle() -> ScoreBundle:
    feat = data.load_features("v1")
    lab = data.load_labels("v1")
    df = feat[["member_id"]].merge(lab, on="member_id", how="left")
    Xraw = _design(feat)
    mu, sd = Xraw.mean(), Xraw.std().replace(0, 1)
    Z = ((Xraw - mu) / sd).to_numpy()
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    folds = np.random.default_rng(7).integers(0, 5, len(Z))

    specs = [  # target name, label column, kind
        ("ip_admit_90d", "ip_admit_next_90d", "prob"),
        ("ed_visit_90d", "ed_visit_next_90d", "prob"),
        ("cost_90d", "total_paid_next_90d", "cost"),
    ]
    scores = pd.DataFrame({"member_id": df["member_id"]})
    driver_frames = []
    for name, ycol, kind in specs:
        y = df[ycol].to_numpy(float)
        pred = np.zeros(len(y))
        contrib = np.zeros_like(Z)
        for k in range(5):
            tr, te = folds != k, folds == k
            if kind == "prob":
                w = _fit_nonneg(_fit_logistic, Z1[tr], y[tr])
                pred[te] = 1 / (1 + np.exp(-Z1[te] @ w))
            else:
                w = _fit_nonneg(_fit_poisson, Z1[tr], y[tr])
                pred[te] = np.exp(Z1[te] @ w)
            # Linear SHAP relative to the training mean (≈0 after standardizing on all rows).
            contrib[te] = (Z[te] - Z[tr].mean(axis=0)) * w[1:]
        scores[f"{name}_{'prob' if kind == 'prob' else 'pred'}"] = pred
        scores[name] = y
        long = pd.DataFrame(contrib, columns=PLACEHOLDER_FEATURES)
        long["member_id"] = df["member_id"].to_numpy()
        long = long.melt(id_vars="member_id", var_name="feature", value_name="shap_value")
        vals = Xraw.assign(member_id=df["member_id"].to_numpy()).melt(
            id_vars="member_id", var_name="feature", value_name="feature_value")
        long = long.merge(vals, on=["member_id", "feature"])
        long["target"] = name
        driver_frames.append(long)
    scores["model_name"] = "placeholder-linear"
    scores["split"] = "out-of-fold"
    drivers = pd.concat(driver_frames, ignore_index=True)
    targets = [Target(n, TARGET_META[n][0], k, f"{n}_{'prob' if k == 'prob' else 'pred'}", n)
               for n, _, k in specs]
    desc = ("Logistic/Poisson models on 16 interpretable features (LACE, HOSPITAL, HCC, utilization), "
            "5-fold out-of-fold scores. Replaced automatically when models/output/scores.parquet exists.")
    ev = []
    for t in targets:
        ev.append(pd.DataFrame({"target": t.name, "model": "placeholder", "member_id": scores["member_id"],
                                "y_true": scores[t.name], "y_pred": scores[t.score_col]}))
        if t.kind == "prob":  # clinical baselines, as ranking scores
            for col, mname in (("lace_total", "lace"), ("hospital_total", "hospital")):
                ev.append(pd.DataFrame({"target": t.name, "model": mname, "member_id": feat["member_id"],
                                        "y_true": scores[t.name], "y_pred": feat[col].astype(float)}))
    evals = pd.concat(ev, ignore_index=True)
    champions = {t.name: "placeholder" for t in targets}
    return ScoreBundle(scores, drivers, targets, "placeholder", desc, {}, evals, champions)


@st.cache_data(show_spinner="Loading risk scores…")
def _cached_bundle(model_dir: str | None, version: str, mtime: float) -> ScoreBundle:
    return _load_model_bundle(Path(model_dir), version) if model_dir else _placeholder_bundle()


def get_bundle() -> ScoreBundle:
    """Scores for the version picked in the sidebar (v1 falls back to the placeholder model)."""
    version = data.current_version()
    d = _find_model_dir(version)
    mtime = max((p.stat().st_mtime for p in d.iterdir()), default=0.0) if d else 0.0
    return _cached_bundle(str(d) if d else None, version, mtime)


# ---------------------------------------------------------------- display helpers
FEATURE_LABELS = {
    "lace_total": "LACE index", "hospital_total": "HOSPITAL score",
    "prior_admits_12mo": "Prior admits (12 mo)", "ip_admits_12mo": "IP admits (12 mo)",
    "ed_visits_6mo": "ED visits (6 mo)", "ed_visits_12mo": "ED visits (12 mo)",
    "charlson_raw_score": "Charlson score", "claims_hcc_count": "HCC count",
    "hcc_risk_score": "HCC risk score (RAF)", "age": "Age",
    "recent_discharge_30d": "Discharged in last 30 days", "lab_albumin_abnormal": "Low albumin",
    "lab_hemoglobin_abnormal": "Low hemoglobin", "log_total_paid_12mo": "Paid amount (12 mo, log $)",
    "avg_prob_non_emergent": "Avoidable ED share (NYU)", "unique_providers_12mo": "Distinct providers (12 mo)",
}


_TOKENS = {"op": "OP", "ed": "ED", "ip": "IP", "hcc": "HCC", "los": "LOS", "bmi": "BMI", "bp": "BP",
           "a1c": "A1c", "egfr": "eGFR", "bun": "BUN", "dx": "dx", "snf": "SNF", "nyu": "NYU"}
FEATURE_LABELS.update({
    "enrollment_hcc_risk_score": "CMS risk score (enrollment)", "condition_count": "Charlson condition count",
    "months_enrolled": "Months enrolled", "plan_type": "Plan type", "gender": "Sex", "ethnicity": "Ethnicity",
    "days_since_last_ed": "Days since last ED visit", "days_since_last_ip_discharge": "Days since discharge",
    "avg_ed_visit_cost": "Avg ED visit cost", "c_hcc_score": "LACE C (HCC variant)",
    "lace_c_hcc_total": "LACE (HCC variant)", "charlson_capped": "Charlson (capped)",
    "claims_hcc_weight": "HCC weight", "claims_hcc_new_6mo": "New HCCs (6 mo)",
    "last_discharge_to_snf": "Last discharge to SNF", "last_discharge_to_home": "Last discharge home",
    "ip_episode_los_12mo": "Index stay LOS", "total_ed_visits": "ED visits (all history)",
})


def feature_label(f: str) -> str:
    if f in FEATURE_LABELS:
        return FEATURE_LABELS[f]
    if f.startswith("has_"):
        return data.pretty_condition(f)
    if f.startswith("lab_"):
        core = f.removeprefix("lab_")
        name, kind = core.rsplit("_", 1)
        name = _TOKENS.get(name, name.capitalize())
        return f"{name} (lab)" if kind == "value" else f"Abnormal {name}"
    if f.startswith("vital_"):
        words = [_TOKENS.get(w, w) for w in f.removeprefix("vital_").split("_")]
        return " ".join(words).capitalize() if words[0] not in _TOKENS.values() else " ".join(words)
    words = f.split("_")
    window = ""
    if words and (words[-1].endswith("mo") or words[-1].endswith("d")) and words[-1][0].isdigit():
        window = f" ({words.pop().replace('mo', ' mo')})"
    text = " ".join(_TOKENS.get(w, w) for w in words)
    return text[:1].upper() + text[1:] + window


def top_driver(drivers: pd.DataFrame, target: str, n: int = 2) -> pd.Series:
    """member_id -> labels of the n strongest risk-increasing drivers for target."""
    d = drivers[(drivers["target"] == target) & (drivers["shap_value"] > 0)]
    d = d.sort_values("shap_value", ascending=False).groupby("member_id").head(n)
    return d.assign(lab=d["feature"].map(feature_label)).groupby("member_id", sort=False)["lab"].agg(", ".join)

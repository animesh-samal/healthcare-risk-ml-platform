"""Train, evaluate and score the care-management risk models.

Targets (see config.TARGETS):
  readmit_30d   unplanned 30-day readmission, one row per discharge       (binary)
  ip_admit_90d  any inpatient admission in the next 90 days, member-month  (binary)
  ed_visit_90d  any ED visit in the next 90 days, member-month             (binary)
  cost_12mo     total paid in the next 12 months, member                    (Tweedie regression)

For each target:
  baselines   binary: LACE, HOSPITAL (logistic on the index score), L2 logistic regression on all features
              cost:   prior-12-month cost (linear), HCC risk score (linear), Tweedie GLM on all features
  champions   LightGBM and XGBoost; the better one on the validation fold becomes champion
              (binary: AUPRC; cost: Tweedie deviance), binary champions are Platt-calibrated on that fold
  challenger  FT-Transformer (ft_transformer.py)
Everything is evaluated on the held-out test rows (out-of-time for readmission / 90-day targets,
member-grouped for cost) and logged to MLflow when it is installed.

Outputs (output/):
  metrics.json               all metrics per target x model, calibration deciles, subgroup AUROC
  test_predictions.parquet   every model's prediction on the test rows (long format)
  scores.parquet / .csv      champion scores per member as of 2026-07-01 (for the UI)
  drivers.parquet            top-10 SHAP drivers per member per target (long format)
  global_importance.parquet  mean |SHAP| per feature per target
  REPORT.md                  readable summary
  artifacts/<target>/        champion model, calibrator, FT-Transformer weights, feature list

Run from healthcare_mock_data/:  python models/cohort.py && python models/train.py [--skip-dl] [--targets ...]
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, TweedieRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C                                    # noqa: E402
from cohort import FEATURES                           # noqa: E402
from metrics import binary_metrics, calibration_table, cost_metrics, subgroup_auroc  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
MODEL_VERSION = C.DATA_VERSION      # model version tracks the mock-data version (v1, v2)
NUM = [c for c in FEATURES if c not in C.CATEGORICAL]

# ---------------------------------------------------------------------------------------------
# hyper-parameters (modest, regularised; readmission has ~660 training discharges)
# ---------------------------------------------------------------------------------------------
LGB_PARAMS = {
    "small": dict(num_leaves=7, min_child_samples=20, learning_rate=0.02, feature_fraction=0.7, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=C.RANDOM_STATE),
    "large": dict(num_leaves=31, min_child_samples=100, learning_rate=0.03, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=C.RANDOM_STATE),
}
XGB_PARAMS = {
    "small": dict(max_depth=3, min_child_weight=5, eta=0.02, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
                  tree_method="hist", seed=C.RANDOM_STATE),
    "large": dict(max_depth=5, min_child_weight=20, eta=0.03, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                  tree_method="hist", seed=C.RANDOM_STATE),
}


# ---------------------------------------------------------------------------------------------
# MLflow (optional)
# ---------------------------------------------------------------------------------------------
class Tracker:
    """Logs to MLflow if it is installed. Tracking URI: $MLFLOW_TRACKING_URI (e.g. "databricks"), else a local
    SQLite store output/mlflow.db with artifacts in output/mlartifacts. Experiment: $MLFLOW_EXPERIMENT."""

    def __init__(self, enabled=True):
        self.mlflow = None
        if not enabled:
            return
        try:
            import mlflow
            uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{C.OUT_DIR / 'mlflow.db'}"
            mlflow.set_tracking_uri(uri)
            name = os.environ.get("MLFLOW_EXPERIMENT", "care-management-risk-models")
            if mlflow.get_experiment_by_name(name) is None and uri.startswith("sqlite"):
                mlflow.create_experiment(name, artifact_location=(C.OUT_DIR / "mlartifacts").as_uri())
            mlflow.set_experiment(name)
            self.mlflow = mlflow
            print(f"MLflow tracking -> {uri}")
        except Exception as e:  # pragma: no cover
            print(f"MLflow not available ({e}); continuing without tracking")

    def log(self, target, model_name, params, metrics, tags=None, model=None, flavor=None, artifacts=()):
        if not self.mlflow:
            return
        m = self.mlflow
        try:
            with m.start_run(run_name=f"{target}-{model_name}"):
                m.set_tags({"target": target, "model": model_name, "model_version": MODEL_VERSION, **(tags or {})})
                m.log_params({k: v for k, v in params.items() if v is not None})
                m.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None})
                for a in artifacts:
                    m.log_artifact(str(a))
                if model is not None and flavor is not None:
                    getattr(m, flavor).log_model(model, name="model")
        except Exception as e:  # pragma: no cover
            print(f"  MLflow logging failed for {target}/{model_name}: {e}")


# ---------------------------------------------------------------------------------------------
# data helpers
# ---------------------------------------------------------------------------------------------
def load_cohort(name):
    return pd.read_parquet(C.COHORT_DIR / f"{name}.parquet")


def categories(df):
    return {c: sorted(df[c].dropna().astype(str).unique()) for c in C.CATEGORICAL}


def to_X(df, cats):
    X = df[FEATURES].copy()
    for c in C.CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in NUM:
        X[c] = X[c].astype(float)
    return X


def fit_valid_split(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=C.VALID_FRACTION, random_state=C.RANDOM_STATE)
    fit_idx, val_idx = next(gss.split(df, groups=df.member_id))
    return df.iloc[fit_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------
def train_lgb(Xf, yf, Xv, yv, task, size):
    p = dict(LGB_PARAMS[size])
    if task == "binary":
        p.update(objective="binary", metric="binary_logloss")
    else:
        p.update(objective="tweedie", tweedie_variance_power=1.5, metric="tweedie")
    dtr, dva = lgb.Dataset(Xf, yf), lgb.Dataset(Xv, yv)
    booster = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(150, verbose=False)])
    return booster, {**p, "best_iteration": booster.best_iteration}


def train_xgb(Xf, yf, Xv, yv, task, size):
    p = dict(XGB_PARAMS[size])
    if task == "binary":
        p.update(objective="binary:logistic", eval_metric="logloss")
    else:
        p.update(objective="reg:tweedie", tweedie_variance_power=1.5, eval_metric="tweedie-nloglik@1.5")
    dtr = xgb.DMatrix(Xf, yf, enable_categorical=True)
    dva = xgb.DMatrix(Xv, yv, enable_categorical=True)
    booster = xgb.train(p, dtr, num_boost_round=3000, evals=[(dva, "valid")], early_stopping_rounds=150,
                        verbose_eval=False)
    return booster, {**p, "best_iteration": booster.best_iteration}


def predict(kind, model, X):
    if kind == "lightgbm":
        return model.predict(X, num_iteration=model.best_iteration)
    return model.predict(xgb.DMatrix(X, enable_categorical=True), iteration_range=(0, model.best_iteration + 1))


def shap_values(kind, model, X):
    """TreeSHAP contributions (log-odds for binary, log-cost for Tweedie). Returns (n x features), base value."""
    if kind == "lightgbm":
        c = model.predict(X, num_iteration=model.best_iteration, pred_contrib=True)
    else:
        c = model.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True,
                          iteration_range=(0, model.best_iteration + 1))
    return c[:, :-1], c[:, -1]


def linear_baseline_pipeline(task):
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore"))
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    pre = ColumnTransformer([("num", num, NUM), ("cat", cat, C.CATEGORICAL)])
    est = (LogisticRegression(C=0.05, max_iter=3000) if task == "binary"
           else TweedieRegressor(power=1.5, link="log", alpha=0.5, max_iter=3000))
    return make_pipeline(pre, est)


def baselines(task, fit, val, test, label):
    """Returns {name: (valid_pred, test_pred)}. Baselines are fit on fit+valid (they do not need early stopping)."""
    tr = pd.concat([fit, val])
    out = {}
    if task == "binary":
        for name, col in (("lace", "lace_total"), ("hospital", "hospital_total")):
            lr = LogisticRegression().fit(tr[[col]], tr[label])
            out[name] = (lr.predict_proba(val[[col]])[:, 1], lr.predict_proba(test[[col]])[:, 1])
        name = "logistic_regression"
    else:
        for name, col in (("prior_cost", "total_paid_12mo"), ("hcc_score", "hcc_risk_score")):
            lr = LinearRegression().fit(tr[[col]], tr[label])
            out[name] = tuple(np.clip(lr.predict(d[[col]]), 1.0, None) for d in (val, test))
        name = "tweedie_glm"
    pipe = linear_baseline_pipeline(task).fit(tr[FEATURES], tr[label])
    pr = (lambda d: pipe.predict_proba(d[FEATURES])[:, 1]) if task == "binary" else (lambda d: pipe.predict(d[FEATURES]))
    out[name] = (pr(val), pr(test))
    return out


# ---------------------------------------------------------------------------------------------
# one target
# ---------------------------------------------------------------------------------------------
def run_target(target, tracker, skip_dl=False):
    cohort_name, label, task = C.TARGETS[target]
    df = load_cohort(cohort_name)
    df = df[df[label].notna()].reset_index(drop=True)
    cats = categories(df)
    train, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    fit, val = fit_valid_split(train)
    size = "small" if len(train) < 5000 else "large"
    print(f"\n=== {target}: fit {len(fit):,} / valid {len(val):,} / test {len(test):,} rows "
          f"({'rate %.3f' % df[label].mean() if task == 'binary' else 'mean $%.0f' % df[label].mean()})")

    Xf, Xv, Xt = to_X(fit, cats), to_X(val, cats), to_X(test, cats)
    yf, yv, yt = fit[label].to_numpy(float), val[label].to_numpy(float), test[label].to_numpy(float)
    evaluate = binary_metrics if task == "binary" else cost_metrics
    res = {"task": task, "cohort": cohort_name, "rows": {"fit": len(fit), "valid": len(val), "test": len(test)},
           "models": {}}
    preds = {}

    # baselines
    for name, (pv, pt) in baselines(task, fit, val, test, label).items():
        res["models"][name] = {"role": "baseline", "valid": evaluate(yv, pv, ci=False) if task == "binary" else evaluate(yv, pv),
                               "test": evaluate(yt, pt)}
        preds[name] = pt
        tracker.log(target, name, {"role": "baseline"}, {f"test_{k}": v for k, v in res["models"][name]["test"].items()
                                                          if not isinstance(v, list)})

    # GBM champions
    gbm = {}
    for kind, fn in (("lightgbm", train_lgb), ("xgboost", train_xgb)):
        t0 = time.time()
        model, params = fn(Xf, yf, Xv, yv, task, size)
        pv, pt = predict(kind, model, Xv), predict(kind, model, Xt)
        gbm[kind] = dict(model=model, params=params, pv=pv, pt=pt)
        res["models"][kind] = {"role": "candidate", "params": {k: v for k, v in params.items() if k != "verbose"},
                               "valid": evaluate(yv, pv, ci=False) if task == "binary" else evaluate(yv, pv),
                               "test": evaluate(yt, pt), "train_seconds": round(time.time() - t0, 1)}
        preds[kind] = pt
        print(f"  {kind}: best_iter {params['best_iteration']}, " + summary(res["models"][kind]["test"], task))

    key = (lambda k: -res["models"][k]["valid"]["auprc"]) if task == "binary" else (
        lambda k: res["models"][k]["valid"]["tweedie_deviance"])
    champ = min(gbm, key=key)
    res["champion"] = champ
    res["models"][champ]["role"] = "champion"
    other = [k for k in gbm if k != champ][0]
    res["models"][other]["role"] = "runner_up"

    # calibrate the champion (Platt scaling on the validation fold)
    calibrator = None
    champ_test = gbm[champ]["pt"]
    if task == "binary":
        calibrator = LogisticRegression(C=1e4).fit(logit(gbm[champ]["pv"]).reshape(-1, 1), yv)
        champ_test = calibrator.predict_proba(logit(gbm[champ]["pt"]).reshape(-1, 1))[:, 1]
        name = f"{champ}_calibrated"
        res["models"][name] = {"role": "champion_calibrated", "test": evaluate(yt, champ_test)}
        preds[name] = champ_test
        res["calibration_test"] = {
            "champion_calibrated": calibration_table(yt, champ_test).to_dict("records"),
            "champion_raw": calibration_table(yt, gbm[champ]["pt"]).to_dict("records")}
        res["subgroups_test"] = subgroup_auroc(test.assign(_p=champ_test), label, "_p")
    else:
        # balance correction: early-stopped Tweedie GBMs under-predict the mean; rescale so the validation
        # fold's mean prediction equals its mean actual cost (ranking metrics are unchanged)
        calibrator = {"scale": float(yv.mean() / gbm[champ]["pv"].mean())}
        champ_test = gbm[champ]["pt"] * calibrator["scale"]
        name = f"{champ}_balanced"
        res["models"][name] = {"role": "champion_calibrated", "test": evaluate(yt, champ_test),
                               "scale": calibrator["scale"]}
        preds[name] = champ_test
        dec = pd.DataFrame({"y": yt, "p": champ_test})
        dec["decile"] = pd.qcut(dec.p.rank(method="first"), 10, labels=False)
        res["calibration_test"] = {"champion": dec.groupby("decile").agg(
            n=("y", "size"), mean_pred=("p", "mean"), mean_actual=("y", "mean")).reset_index().to_dict("records")}

    # deep-learning challenger
    if not skip_dl:
        from ft_transformer import FTModel
        t0 = time.time()
        small = len(fit) < 5000
        ft = FTModel(NUM, C.CATEGORICAL, task="binary" if task == "binary" else "tweedie",
                     epochs=80 if small else 25, batch_size=128 if small else 512, patience=10 if small else 4,
                     lr=5e-4 if small else 1e-3)
        ft.fit(fit[FEATURES], yf, val[FEATURES], yv)
        pv, pt = ft.predict(val[FEATURES]), ft.predict(test[FEATURES])
        res["models"]["ft_transformer"] = {
            "role": "challenger", "params": {"d": 32, "layers": 2, "heads": 4, "best_epoch": ft.best_epoch},
            "valid": evaluate(yv, pv, ci=False) if task == "binary" else evaluate(yv, pv),
            "test": evaluate(yt, pt), "train_seconds": round(time.time() - t0, 1)}
        preds["ft_transformer"] = pt
        print(f"  ft_transformer: best_epoch {ft.best_epoch}, {time.time() - t0:.0f}s, "
              + summary(res["models"]["ft_transformer"]["test"], task))
        art = C.ARTIFACT_DIR / target
        art.mkdir(parents=True, exist_ok=True)
        import torch
        torch.save({"state_dict": ft.net.state_dict(), "y_scale": ft.y_scale}, art / "ft_transformer.pt")
        joblib.dump(ft.pre, art / "ft_preprocessor.joblib")
        tracker.log(target, "ft_transformer", res["models"]["ft_transformer"]["params"],
                    {f"test_{k}": v for k, v in res["models"]["ft_transformer"]["test"].items() if not isinstance(v, list)},
                    tags={"role": "challenger"})

    # save champion + log GBMs
    art = C.ARTIFACT_DIR / target
    art.mkdir(parents=True, exist_ok=True)
    for kind, g in gbm.items():
        path = art / (f"{kind}.txt" if kind == "lightgbm" else f"{kind}.json")
        g["model"].save_model(str(path))
        tracker.log(target, kind, g["params"],
                    {f"test_{k}": v for k, v in res["models"][kind]["test"].items() if not isinstance(v, list)},
                    tags={"role": res["models"][kind]["role"]}, model=g["model"],
                    flavor="lightgbm" if kind == "lightgbm" else "xgboost")
    if calibrator is not None:
        joblib.dump(calibrator, art / "calibrator.joblib")
    (art / "model_info.json").write_text(json.dumps({
        "target": target, "task": task, "champion": champ, "model_version": MODEL_VERSION, "features": FEATURES,
        "categories": cats, "best_iteration": int(gbm[champ]["params"]["best_iteration"]),
        "calibration": calibrator if isinstance(calibrator, dict) else "platt (calibrator.joblib)"}, indent=2, default=str))

    # test predictions (long)
    tp = pd.concat([pd.DataFrame({"target": target, "model": m, "member_id": test.member_id,
                                  "index_date": test.index_date, "y_true": yt, "y_pred": p})
                    for m, p in preds.items()], ignore_index=True)
    return res, tp, dict(kind=champ, model=gbm[champ]["model"], calibrator=calibrator, cats=cats, task=task,
                         test=test, Xt=Xt)


def summary(m, task):
    if task == "binary":
        return f"AUROC {m['auroc']:.3f}  AUPRC {m['auprc']:.3f}  P@5% {m['precision_at_top5pct']:.3f}"
    return f"deviance {m['tweedie_deviance']:.1f}  Gini {m['gini_normalised']:.3f}  top5% capture {m['cost_capture_top5pct']:.3f}"


# ---------------------------------------------------------------------------------------------
# scoring for the UI
# ---------------------------------------------------------------------------------------------
def score_champion(ch, df):
    X = to_X(df, ch["cats"])
    raw = predict(ch["kind"], ch["model"], X)
    if isinstance(ch["calibrator"], dict):
        raw = raw * ch["calibrator"]["scale"]
    elif ch["calibrator"] is not None:
        raw = ch["calibrator"].predict_proba(logit(raw).reshape(-1, 1))[:, 1]
    sv, base = shap_values(ch["kind"], ch["model"], X)
    return raw, sv, base


def top_drivers(target, df, X, sv, k=10):
    absv = np.abs(sv)
    order = np.argsort(-absv, axis=1)[:, :k]
    rows = np.repeat(np.arange(len(df)), k)
    cols = order.ravel()
    fmt = lambda v: "" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) and abs(v) < 1e4 else
                                            f"{v:.0f}" if isinstance(v, float) else str(v))
    vals = [fmt(v) for v in X.to_numpy(object)[rows, cols]]
    return pd.DataFrame({
        "member_id": df.member_id.to_numpy()[rows], "target": target, "rank": np.tile(np.arange(1, k + 1), len(df)),
        "feature": np.array(FEATURES)[cols], "feature_value": vals,
        "shap_value": sv[rows, cols].round(4),
        "direction": np.where(sv[rows, cols] > 0, "raises risk", "lowers risk")})


def build_scores(champs):
    scoring = pd.read_parquet(C.COHORT_DIR / "scoring.parquet")
    readm = pd.read_parquet(C.COHORT_DIR / "scoring_readmission.parquet")
    snap = load_cohort("snapshot")
    snap_lab = snap[snap.index_date == C.SCORING_DATE][["member_id", "ip_admit_90d", "ed_visit_90d"]]
    scores = scoring[["member_id", "age", "gender", "ethnicity", "plan_type", "hcc_risk_score", "lace_total",
                      "hospital_total", "total_paid_12mo"]].copy()
    drivers, importance = [], []
    for target, ch in champs.items():
        cohort_name, label, task = C.TARGETS[target]
        src = readm if target == "readmit_30d" else scoring
        p, sv, _ = score_champion(ch, src)
        X = to_X(src, ch["cats"])
        col = f"{target}_prob" if task == "binary" else f"{target}_pred"
        s = pd.DataFrame({"member_id": src.member_id, col: p})
        if target == "readmit_30d":
            s["readmit_index_discharge_date"] = src.discharge_date.dt.date.astype(str).values
        scores = scores.merge(s, on="member_id", how="left")
        scores[f"{target}_pctile"] = (scores[col].rank(pct=True) * 100).round(1)
        drivers.append(top_drivers(target, src, X, sv))
        # global importance on the held-out test rows
        tsv, _ = shap_values(ch["kind"], ch["model"], ch["Xt"])
        importance.append(pd.DataFrame({"target": target, "feature": FEATURES,
                                        "mean_abs_shap": np.abs(tsv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
                          .assign(rank=lambda d: np.arange(1, len(d) + 1)))
    scores = scores.merge(snap_lab, on="member_id", how="left")
    scores = scores.merge(readm[["member_id", "readmit_30d"]], on="member_id", how="left")
    # simple tiering for care-management outreach
    pct_cols = [c for c in scores if c.endswith("_pctile")]
    scores["max_pctile"] = scores[pct_cols].max(axis=1)
    scores["risk_tier"] = pd.cut(scores.max_pctile, [-1, 80, 95, 100], labels=["low", "rising", "high"]).astype(str)
    scores["index_date"] = str(C.SCORING_DATE.date())
    scores["model_version"] = MODEL_VERSION
    scores["model_name"] = ";".join(f"{t}={c['kind']}" for t, c in champs.items())
    scores["split"] = "test"      # 2026-07-01 is the out-of-time test snapshot; no model was fit on it
    return scores, pd.concat(drivers, ignore_index=True), pd.concat(importance, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------
def write_report(all_res, importance, path):
    L = [f"# Care-management risk models: results ({MODEL_VERSION}, data {C.RAW_DIR.name})", "",
         f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} by `models/train.py`. Test rows are held out: "
         "out-of-time for readmission (discharges from 2026-03-01) and the 90-day targets (2026-07-01 snapshot), "
         "member-grouped 20% for 12-month cost.", ""]
    for target, r in all_res.items():
        L += [f"## {target}  (champion: {r['champion']})", "",
              f"Rows: fit {r['rows']['fit']:,}, valid {r['rows']['valid']:,}, test {r['rows']['test']:,}.", ""]
        if r["task"] == "binary":
            L += ["| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |",
                  "|---|---|---|---|---|---|---|---|"]
            for m, v in r["models"].items():
                t = v["test"]
                L.append(f"| {m} | {v['role']} | {t['auroc']:.3f} ({t['auroc_ci95'][0]:.2f}-{t['auroc_ci95'][1]:.2f}) | "
                         f"{t['auprc']:.3f} ({t['auprc_ci95'][0]:.2f}-{t['auprc_ci95'][1]:.2f}) | {t['brier']:.4f} | "
                         f"{t['ece']:.4f} | {t['precision_at_top5pct']:.3f} | {t['lift_at_top5pct']:.1f} |")
            t = next(iter(r["models"].values()))["test"]
            L += ["", f"Test prevalence {t['prevalence']:.3f} ({t['positives']} positives of {t['n']})."]
        else:
            L += ["| model | role | Tweedie deviance | MAE | R² | Gini | top-5% cost capture | mean pred / actual |",
                  "|---|---|---|---|---|---|---|---|"]
            for m, v in r["models"].items():
                t = v["test"]
                L.append(f"| {m} | {v['role']} | {t['tweedie_deviance']:.1f} | {t['mae']:,.0f} | {t['r2']:.3f} | "
                         f"{t['gini_normalised']:.3f} | {t['cost_capture_top5pct']:.3f} | "
                         f"{t['mean_pred']:,.0f} / {t['mean_actual']:,.0f} |")
        top = importance[importance.target == target].head(10)
        L += ["", "Top drivers (mean |SHAP| on test): " + ", ".join(top.feature), ""]
    path.write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=list(C.TARGETS))
    ap.add_argument("--skip-dl", action="store_true", help="skip the FT-Transformer challenger")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(enabled=not args.no_mlflow)
    all_res, all_tp, champs = {}, [], {}
    for target in args.targets:
        res, tp, ch = run_target(target, tracker, skip_dl=args.skip_dl)
        all_res[target], champs[target] = res, ch
        all_tp.append(tp)
    scores, drivers, importance = build_scores(champs)
    scores.to_parquet(C.OUT_DIR / "scores.parquet", index=False)
    scores.to_csv(C.OUT_DIR / "scores.csv", index=False)
    drivers.to_parquet(C.OUT_DIR / "drivers.parquet", index=False)
    importance.to_parquet(C.OUT_DIR / "global_importance.parquet", index=False)
    pd.concat(all_tp, ignore_index=True).to_parquet(C.OUT_DIR / "test_predictions.parquet", index=False)
    (C.OUT_DIR / "metrics.json").write_text(json.dumps(all_res, indent=2, default=str))
    write_report(all_res, importance, C.OUT_DIR / "REPORT.md")
    print(f"\nwrote {C.OUT_DIR}/scores.parquet ({len(scores):,} members), drivers.parquet ({len(drivers):,} rows), "
          "metrics.json, REPORT.md")


if __name__ == "__main__":
    main()

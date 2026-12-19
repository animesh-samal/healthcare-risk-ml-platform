"""Train the event-level attack classifier (supervised, LightGBM) and the anomaly model (unsupervised, Isolation
Forest) on the replayed stream features; evaluate honestly on a later, unseen time window; log + register in MLflow.

Split by time, never shuffled: day 0 burn-in (featurizer state warming up, dropped), days 1-7 train, 8-9 validation
(thresholds chosen here), 10-13 test (reported). The test window also contains an attack variant the classifier has
never seen (residential_proxy_stuffing).

    python -m threats.train_stream_models [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from threats import config as C
from threats.detection import AlertDeduper, Detector, iforest_matrix
from threats.evaluate import campaign_metrics, campaign_summary, event_metrics, per_type_recall
from threats.features import CATEGORICAL, FEATURES

DAY_MS = 86_400_000


def load():
    X = pd.read_parquet(C.FEATURES_PATH)
    t = pd.read_parquet(C.TRUTH_PATH)
    assert (X.event_id.values == t.event_id.values).all()
    t0 = int(pd.Timestamp(C.START).value // 1_000_000)
    day = ((X.ts - t0) // DAY_MS).to_numpy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("int32")
    return X, t, day


def threshold_for_precision(y, s, target):
    p, r, th = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= target)[0]
    return float(th[ok[0]]) if len(ok) else float(th[-1])


def alerts_after_dedup(events: pd.DataFrame, scored: pd.DataFrame, truth: pd.DataFrame) -> dict:
    d = AlertDeduper()
    keep = []
    idx = np.flatnonzero(scored.alert.to_numpy())
    ev = events.iloc[idx]
    types = scored.alert_type.to_numpy()[idx]
    for (ts, user, ip), at in zip(ev[["ts", "user_id", "src_ip"]].itertuples(index=False, name=None), types):
        keep.append(d.offer(at, {"ts": ts, "user_id": user, "src_ip": ip}))
    keep = np.array(keep, dtype=bool)
    lab = truth.label.to_numpy()[idx][keep]
    src = scored.source.to_numpy()[idx][keep]
    days = (events.ts.max() - events.ts.min()) / DAY_MS
    out = {"alerts": int(keep.sum()), "alerts_true": int((lab != "benign").sum()),
           "alerts_false": int((lab == "benign").sum()), "days": round(float(days), 2)}
    out["alert_precision"] = round(out["alerts_true"] / max(out["alerts"], 1), 3)
    out["false_alerts_per_day"] = round(out["alerts_false"] / max(days, 1e-9), 1)
    out["false_alerts_by_source"] = pd.Series(src[lab == "benign"]).value_counts().to_dict()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--precision-target", type=float, default=0.95, help="validation precision for the classifier threshold")
    ap.add_argument("--anomaly-budget", type=float, default=0.002, help="share of training events the anomaly model may flag")
    a = ap.parse_args()

    X, truth, day = load()
    events = pd.read_parquet(C.EVENTS_PATH, columns=["event_id", "ts", "user_id", "src_ip"])
    tr = (day >= 1) & (day < C.TRAIN_DAYS)
    va = (day >= C.TRAIN_DAYS) & (day < C.TRAIN_DAYS + C.VALID_DAYS)
    te = day >= C.TRAIN_DAYS + C.VALID_DAYS
    known = truth.label.isin(C.ATTACK_TYPES).to_numpy()
    assert not (~known & (tr | va)).any(), "novel attacks must not leak into train/valid"
    classes = C.ATTACK_TYPES
    missing = sorted(set(classes) - set(truth.label[tr]))
    if missing:
        raise SystemExit(f"No training-window (days 1-{C.TRAIN_DAYS - 1}) examples of {missing}; "
                         "regenerate the events with another --seed or a larger --scale.")
    y = truth.label.map({c: i for i, c in enumerate(classes)})
    Xf = X[FEATURES]

    # ---- supervised attack classifier ----------------------------------------------------------------------------
    counts = y[tr].value_counts()
    w = y[tr].map(lambda k: min(50.0, (counts.max() / counts[k]) ** 0.5)).to_numpy()  # tempered class weights
    params = dict(objective="multiclass", n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
    t = time.perf_counter()
    clf = lgb.LGBMClassifier(**params)
    clf.fit(Xf[tr], y[tr].astype(int), sample_weight=w, categorical_feature=CATEGORICAL,
            eval_set=[(Xf[va], y[va].astype(int))], callbacks=[lgb.early_stopping(30, verbose=False)])
    clf_secs = time.perf_counter() - t
    clf.classes_names = classes
    p_va = 1 - clf.predict_proba(Xf[va])[:, 0]
    clf_thr = threshold_for_precision((y[va] != 0).to_numpy(), p_va, a.precision_target)

    # ---- unsupervised anomaly model (no labels used) ---------------------------------------------------------------
    rng = np.random.default_rng(0)
    tr_idx = np.flatnonzero(tr)
    samp = rng.choice(tr_idx, size=min(200_000, len(tr_idx)), replace=False)
    t = time.perf_counter()
    iso = IsolationForest(n_estimators=200, max_samples=4096, random_state=0, n_jobs=4)
    iso.fit(iforest_matrix(Xf.iloc[samp]))
    if_secs = time.perf_counter() - t
    if_thr = float(np.quantile(-iso.score_samples(iforest_matrix(Xf.iloc[samp])), 1 - a.anomaly_budget))

    bundle = dict(clf=clf, classes=classes, clf_threshold=clf_thr, iforest=iso, if_threshold=if_thr,
                  features=FEATURES, trained_at=pd.Timestamp.utcnow().isoformat())
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, C.ARTIFACT_DIR / "stream_models.joblib")

    # ---- evaluation on the test window -----------------------------------------------------------------------------
    det = Detector(bundle)
    t = time.perf_counter()
    S = det.score(X[te].reset_index(drop=True))
    batch_rate = te.sum() / (time.perf_counter() - t)
    T = truth[te].reset_index(drop=True)
    E = events[te].reset_index(drop=True)
    em = event_metrics(T, S)
    ptr = per_type_recall(T, S)
    camps = pd.read_csv(C.CAMPAIGNS_PATH)
    cm = campaign_metrics(T, S.alert.to_numpy(), camps)
    cs = campaign_summary(cm)
    am = alerts_after_dedup(E, S, T)
    # also: what would the classifier alone and the rules alone miss on the novel variant
    report = dict(split=dict(train_events=int(tr.sum()), valid_events=int(va.sum()), test_events=int(te.sum())),
                  thresholds=dict(clf=clf_thr, iforest=if_thr, precision_target=a.precision_target,
                                  anomaly_budget=a.anomaly_budget),
                  training_seconds=dict(classifier=round(clf_secs, 1), iforest=round(if_secs, 1)),
                  batch_scoring_events_per_s=round(batch_rate), event_metrics=em, alerts=am,
                  per_type_recall=ptr.reset_index().to_dict("records"), campaigns=cs.reset_index().to_dict("records"))
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUTPUT_DIR / "stream_eval.json").write_text(json.dumps(report, indent=2, default=float))
    md = ["# Event threat detection: test-window evaluation (days 10-13, synthetic)", "",
          f"Test events: {te.sum():,} ({int(T.label.ne('benign').sum()):,} attack). Thresholds: classifier "
          f"p_attack >= {clf_thr:.3f} (validation precision >= {a.precision_target}); Isolation Forest top "
          f"{a.anomaly_budget:.1%} of training scores.", "",
          "## Event level", "", pd.Series(em).round(4).to_frame("value").to_markdown(), "",
          "## Recall by attack type (residential_proxy_stuffing was never seen in training)", "", ptr.to_markdown(), "",
          "## Campaign level (time to first alert)", "", cs.to_markdown(), "",
          "## Analyst view: alerts after 15-minute de-duplication per (type, entity)", "",
          pd.Series({k: v for k, v in am.items() if k != 'false_alerts_by_source'}).to_frame("value").to_markdown(), "",
          f"False alerts by source: {am['false_alerts_by_source']}", ""]
    (C.OUTPUT_DIR / "stream_eval.md").write_text("\n".join(md))
    cm.to_csv(C.OUTPUT_DIR / "stream_campaigns_test.csv", index=False)
    print("\n".join(md))

    if not a.no_mlflow:
        log_mlflow(bundle, params, report, Xf.iloc[samp[:1000]])


def log_mlflow(bundle, params, report, sample):
    mlflow, mcfg = C.setup_mlflow()
    if mlflow is None:
        return
    from mlflow.tracking import MlflowClient
    C.set_experiment(mlflow, mcfg, "threats_event_detection")
    client = MlflowClient()
    with mlflow.start_run(run_name="event_detector") as run:
        mlflow.set_tags({"mlops.kind": "training", "domain": "security", "data": "synthetic"})
        mlflow.log_params({f"clf_{k}": v for k, v in params.items()})
        mlflow.log_params({"clf_threshold": round(bundle["clf_threshold"], 4), "if_threshold": round(bundle["if_threshold"], 4),
                           "features": len(FEATURES)})
        flat = {k: v for k, v in report["event_metrics"].items()}
        flat.update({f"alerts_{k}": v for k, v in report["alerts"].items() if isinstance(v, (int, float))})
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(C.OUTPUT_DIR / "stream_eval.md"), "evaluation")
        mlflow.log_artifact(str(C.OUTPUT_DIR / "stream_eval.json"), "evaluation")
        for key, model in (("event_classifier", bundle["clf"]), ("event_anomaly", bundle["iforest"])):
            name = C.registered_name(mlflow, mcfg, key)
            inp = sample if key == "event_classifier" else iforest_matrix(sample)
            info = mlflow.sklearn.log_model(model, name=key, input_example=inp[:5], registered_model_name=name,
                                            serialization_format="cloudpickle")
            v = info.registered_model_version
            try:
                client.get_model_version_by_alias(name, mcfg.CHAMPION)
                client.set_registered_model_alias(name, mcfg.CHALLENGER, v)
            except Exception:
                client.set_registered_model_alias(name, mcfg.CHAMPION, v)
            print(f"registered {name} v{v}")
        print(f"MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()

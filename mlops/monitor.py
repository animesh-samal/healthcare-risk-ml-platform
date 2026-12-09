"""Drift + fairness + (when labels exist) performance monitoring for a scored batch.

    python -m mlops.monitor --task ip90                                    # latest scores vs training reference
    python -m mlops.monitor --task ip90 --features mlops/outputs/sim/member_features_shifted.csv \
                            --scores mlops/outputs/scores/<file>.parquet --no-labels

Compares the current feature snapshot and scores with monitoring/reference.parquet logged on the
scored model version's training run (training features + training scores).

  * Feature drift: PSI per feature (<0.1 stable, 0.1-0.25 moderate, >0.25 major), ranked by SHAP importance.
  * Prediction drift: PSI of risk_score.
  * Fairness by gender and ethnicity at the outreach threshold (top 5% of the current batch). Selection
    rate and mean score need no labels; TPR / AUROC / calibration need outcomes, so they are computed
    only when labels are available (in production, ~90 days after scoring).
  * Performance: metrics on labelled members, restricted to the test split so training rows don't
    inflate them.

Output: mlops/outputs/monitoring/<task>_<timestamp>/ {report.json, report.md, feature_drift.csv,
fairness.csv} and an MLflow run tagged mlops.kind=monitoring. Databricks equivalent: Lakehouse Monitoring
on the scores table (see mlops/databricks/README.md).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from mlops import config, data, metrics

MON_DIR = config.OUTPUT_DIR / "monitoring"
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25


def latest_scores(task_key: str) -> Path:
    files = sorted((config.OUTPUT_DIR / "scores").glob(f"{task_key}_2*.parquet"))
    if not files:
        raise SystemExit("No batch scores found; run `python -m mlops.batch_score` first.")
    return files[-1]


def monitor(task_key: str, features_path: str | None = None, scores_path: str | None = None,
            use_labels: bool = True) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    config.set_experiment(task)
    client, name = MlflowClient(), config.registered_name(task)

    scores = pd.read_parquet(scores_path or latest_scores(task.key))
    version = str(scores.model_version.iloc[0])
    mv = client.get_model_version(name, version)
    ref = pd.read_parquet(mlflow.artifacts.download_artifacts(run_id=mv.run_id,
                                                              artifact_path="monitoring/reference.parquet"))
    imp = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=mv.run_id,
                                                          artifact_path="evaluation/shap_importance.csv"))
    cur = data.load_features(features_path or config.FEATURES_PATH)
    cur = cur.merge(scores[[config.ID_COL, "risk_score"]], on=config.ID_COL, how="inner").copy()
    feats = [c for c in ref.columns if c not in (config.ID_COL, "risk_score")]

    # ---- drift ------------------------------------------------------------------------------
    drift = pd.DataFrame({"feature": feats, "psi": [metrics.psi(ref[f], cur[f]) for f in feats]})
    drift = drift.merge(imp, on="feature", how="left").fillna({"mean_abs_shap": 0})
    drift["importance_rank"] = drift.mean_abs_shap.rank(ascending=False, method="first").astype(int)
    drift["status"] = np.select([drift.psi >= PSI_MAJOR, drift.psi >= PSI_MODERATE], ["major", "moderate"], "stable")
    drift = drift.sort_values("psi", ascending=False)
    pred_psi = metrics.psi(ref.risk_score, cur.risk_score)
    top10 = drift[drift.importance_rank <= 10]

    report = {
        "task": task.key, "model": name, "model_version": version, "rows": len(cur),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_path": str(features_path or config.FEATURES_PATH),
        "drift": {"prediction_psi": pred_psi,
                  "n_features_major": int((drift.status == "major").sum()),
                  "n_features_moderate": int((drift.status == "moderate").sum()),
                  "share_features_major": float((drift.status == "major").mean()),
                  "top10_important_max_psi": float(top10.psi.max()),
                  "top_drifted": drift.head(5)[["feature", "psi", "importance_rank"]].round(4).to_dict("records")},
    }

    # ---- fairness + performance ---------------------------------------------------------------
    thr = float(np.quantile(cur.risk_score, 1 - task.top_k_frac))
    labelled = None
    if use_labels and task.cohort is None:   # cohort tasks: outcome monitoring not wired in v1
        lab = data.load_labels()[[config.ID_COL, task.label]]
        labelled = cur.merge(lab, on=config.ID_COL, how="inner")
        labelled = labelled[labelled[config.ID_COL].map(data.split_of) == "test"]
        if labelled.empty:
            labelled = None
    fair_tables, fair_summary = [], {}
    for attr in config.SENSITIVE_ATTRS:
        if labelled is not None:
            t, s = metrics.fairness_report(labelled, attr, task.label, "risk_score", thr, task.kind)
        else:   # label-free view: who gets selected for outreach
            t = (cur.assign(sel=cur.risk_score >= thr).groupby(attr)
                 .agg(n=("sel", "size"), selection_rate=("sel", "mean"), mean_pred=("risk_score", "mean"))
                 .reset_index().rename(columns={attr: "group"}).assign(attribute=attr))
            big = t[t.n >= metrics.FAIRNESS_MIN_N]
            s = {"selection_rate_ratio": float(big.selection_rate.min() / max(big.selection_rate.max(), 1e-9)),
                 "passed": None, "note": "labels not available; outcome-based fairness deferred"}
        fair_tables.append(t)
        fair_summary[attr] = s
    report["fairness"] = fair_summary
    report["fairness_passed"] = all(s.get("passed") in (True, None) for s in fair_summary.values())
    if labelled is not None:
        y, p = labelled[task.label].to_numpy(), labelled.risk_score.to_numpy()
        perf = (metrics.classification_metrics(y, p, task.top_k_frac) if task.kind == "classification"
                else metrics.regression_metrics(y, p, task.top_k_frac))
        report["performance"] = {k: float(v) for k, v in perf.items()}
        report["performance_rows"] = int(len(labelled))

    # ---- write + log --------------------------------------------------------------------------
    out_dir = MON_DIR / f"{task.key}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir.mkdir(parents=True, exist_ok=True)
    drift.round(5).to_csv(out_dir / "feature_drift.csv", index=False)
    pd.concat(fair_tables).round(5).to_csv(out_dir / "fairness.csv", index=False)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (out_dir / "report.md").write_text(_markdown(report, drift, pd.concat(fair_tables)))
    with mlflow.start_run(run_name=f"monitor-v{version}"):
        mlflow.set_tags({"mlops.kind": "monitoring", "task": task.key, "model_version": version,
                         "features_path": report["features_path"]})
        mlflow.log_metrics({"prediction_psi": pred_psi, "n_features_major_drift": report["drift"]["n_features_major"],
                            "top10_important_max_psi": report["drift"]["top10_important_max_psi"],
                            "fairness_passed": float(report["fairness_passed"])})
        for attr, s in fair_summary.items():
            mlflow.log_metrics({f"fairness_{attr}_{k}": float(v) for k, v in s.items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)})
        if "performance" in report:
            mlflow.log_metrics({f"current_{k}": v for k, v in report["performance"].items()})
        mlflow.log_artifacts(str(out_dir), "monitoring_report")
    report["report_dir"] = str(out_dir)
    print(json.dumps({k: report[k] for k in ("model_version", "rows", "drift", "fairness_passed", "report_dir")},
                     indent=2, default=float))
    return report


def _md_table(df: pd.DataFrame) -> str:
    """Tiny markdown table writer (avoids a tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    rows = [" | ".join(cols), " | ".join("---" for _ in cols)]
    rows += [" | ".join("" if pd.isna(v) else str(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


def _markdown(r, drift, fair) -> str:
    d = r["drift"]
    lines = [f"# Monitoring report: {r['task']} (model {r['model']} v{r['model_version']})", "",
             f"Generated {r['generated_at']} on {r['rows']} members from `{r['features_path']}`.", "",
             "## Drift", f"- Prediction PSI: **{d['prediction_psi']:.3f}**",
             f"- Features with major drift (PSI >= {PSI_MAJOR}): {d['n_features_major']}; moderate: {d['n_features_moderate']}",
             f"- Max PSI among the 10 most important features: {d['top10_important_max_psi']:.3f}", "",
             _md_table(drift.head(10)[["feature", "psi", "importance_rank", "status"]].round(3)), "",
             "## Fairness (gender, ethnicity)", f"Passed: **{r['fairness_passed']}**", "",
             _md_table(fair.round(3)), ""]
    if "performance" in r:
        lines += ["## Performance (labelled test-split members)", "",
                  _md_table(pd.Series(r["performance"]).round(4).rename_axis("metric").reset_index(name="value")), ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(config.TASKS))
    ap.add_argument("--features", help="current feature snapshot (default data/features/member_features.csv)")
    ap.add_argument("--scores", help="batch score parquet (default: latest for the task)")
    ap.add_argument("--no-labels", action="store_true", help="labels not yet available for this batch")
    a = ap.parse_args()
    monitor(a.task, a.features, a.scores, not a.no_labels)


if __name__ == "__main__":
    main()

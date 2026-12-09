"""Retraining trigger: read the latest monitoring report, decide, and (unless --dry-run) retrain + gated promote.

    python -m mlops.retrain --task ip90 --dry-run         # just print the decision
    python -m mlops.retrain --task ip90                   # retrain if a rule fires, then registry promote gate
    python -m mlops.retrain --task ip90 --force           # retrain regardless (e.g. new model code landed)
    python -m mlops.retrain --task ip90 --trainer models.readmission:train

Rules (any one fires; thresholds are assumptions to tune):
  R1 prediction drift      prediction PSI >= 0.20
  R2 key-feature drift     max PSI among the 10 most important features >= 0.25
  R3 broad drift           >= 10% of features with PSI >= 0.25
  R4 performance decay     current primary metric < 90% of the champion's training-time test metric (needs labels)
  R5 fairness              fairness gate failed on labelled data
  R6 staleness             champion older than 90 days
Schedule: Databricks Workflow task after monitoring (mlops/databricks/README.md), or cron locally.
"""
from __future__ import annotations

import argparse
import json
import time

import mlflow
from mlflow.tracking import MlflowClient

from mlops import config, registry, train
from mlops.monitor import MON_DIR

PRED_PSI, KEY_FEATURE_PSI, BROAD_SHARE, PERF_RATIO, MAX_AGE_DAYS = 0.20, 0.25, 0.10, 0.90, 90


def latest_report(task_key: str) -> dict:
    dirs = sorted(MON_DIR.glob(f"{task_key}_2*"))
    if not dirs:
        raise SystemExit("No monitoring report; run `python -m mlops.monitor` first.")
    return json.loads((dirs[-1] / "report.json").read_text()) | {"report_dir": str(dirs[-1])}


def decide(task_key: str) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    client, name = MlflowClient(), config.registered_name(task)
    champ = client.get_model_version_by_alias(name, config.CHAMPION)
    rep = latest_report(task.key)
    d = rep["drift"]
    reasons = []
    if d["prediction_psi"] >= PRED_PSI:
        reasons.append(f"R1 prediction PSI {d['prediction_psi']:.3f} >= {PRED_PSI}")
    if d["top10_important_max_psi"] >= KEY_FEATURE_PSI:
        reasons.append(f"R2 key-feature PSI {d['top10_important_max_psi']:.3f} >= {KEY_FEATURE_PSI}")
    if d["share_features_major"] >= BROAD_SHARE:
        reasons.append(f"R3 {d['share_features_major']:.0%} of features with major drift")
    perf = rep.get("performance")
    if perf:
        base = mlflow.get_run(champ.run_id).data.metrics.get(f"test_{task.primary_metric}")
        cur = perf.get(task.primary_metric)
        if base and cur is not None and cur < PERF_RATIO * base:
            reasons.append(f"R4 {task.primary_metric} {cur:.4f} < {PERF_RATIO:.0%} of champion {base:.4f}")
    if rep.get("fairness_passed") is False:
        reasons.append("R5 fairness gate failed")
    age_days = (time.time() * 1000 - champ.creation_timestamp) / 86_400_000
    if age_days > MAX_AGE_DAYS:
        reasons.append(f"R6 champion is {age_days:.0f} days old")
    return {"task": task.key, "champion_version": champ.version, "champion_trainer": champ.tags.get("trainer"),
            "report": rep["report_dir"], "retrain": bool(reasons), "reasons": reasons}


def run(task_key: str, dry_run=False, force=False, trainer: str | None = None) -> dict:
    task = config.get_task(task_key)
    dec = decide(task_key)
    if force and not dec["retrain"]:
        dec["reasons"].append("forced")
    dec["retrain"] = dec["retrain"] or force
    config.set_experiment(task)
    with mlflow.start_run(run_name="retrain-trigger"):
        mlflow.set_tags({"mlops.kind": "retrain_trigger", "task": task.key, "decision": str(dec["retrain"]),
                         "reasons": "; ".join(dec["reasons"]) or "none", "dry_run": str(dry_run),
                         "monitoring_report": dec["report"]})
    if dec["retrain"] and not dry_run:
        # Assumption: retrain on the current labelled feature table. In production this is a fresh
        # rolling cohort (new index date) built by the Databricks feature pipeline.
        spec = trainer or dec["champion_trainer"] or "placeholder"
        res = train.run(task.key, spec, run_name=f"{task.key}-retrain", set_champion_if_missing=False)
        dec["challenger_version"] = res["version"]
        dec["promotion"] = registry.promote(task.key)
    print(json.dumps(dec, indent=2, default=str))
    return dec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(config.TASKS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trainer", help="override the champion's trainer (module:function)")
    a = ap.parse_args()
    run(a.task, a.dry_run, a.force, a.trainer)


if __name__ == "__main__":
    main()

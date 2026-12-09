"""Champion/challenger registry flow.

    python -m mlops.registry status   --task ip90
    python -m mlops.registry promote  --task ip90             # gated: challenger must beat champion and pass fairness
    python -m mlops.registry promote  --task ip90 --force     # manual override (still logged)
    python -m mlops.registry rollback --task ip90             # champion <- previous_champion

Promotion gate (assumptions, tune with the business):
  * both versions are re-scored on the SAME current holdout (test split), so the comparison is fair even
    if the data was refreshed since the champion was trained;
  * challenger primary metric > champion primary metric + MIN_DELTA (a tie keeps the champion);
  * challenger passes the fairness gate (mlops.metrics MAX_TPR_GAP / MAX_AUROC_GAP).
Every decision is logged as an MLflow run tagged mlops.kind=promotion, so there is an audit trail.
"""
from __future__ import annotations

import argparse
import json

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

from mlops import config, data, metrics

MIN_DELTA = {"auprc": 0.0, "neg_rmse": 0.0}


def _version(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except Exception:
        return None


def status(task_key: str) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    client, name = MlflowClient(), config.registered_name(task)
    out = {"model": name}
    for alias in (config.CHAMPION, config.CHALLENGER, config.PREVIOUS):
        v = _version(client, name, alias)
        out[alias] = None if v is None else {"version": v.version, "run_id": v.run_id, "tags": v.tags}
    return out


def holdout_scores(model_uri: str, task) -> dict:
    df = data.load_training_frame(task)
    test = df[df.split == "test"]
    model = mlflow.pyfunc.load_model(model_uri)
    feats = [c for c in test.columns if c not in config.NON_FEATURES and c != task.label]
    pred = model.predict(test[feats], params={"explain": False})
    p, y = pred["risk_score"].to_numpy(), test[task.label].to_numpy()
    m = (metrics.classification_metrics(y, p, task.top_k_frac) if task.kind == "classification"
         else metrics.regression_metrics(y, p, task.top_k_frac))
    thr = float(np.quantile(p, 1 - task.top_k_frac))
    fair = True
    for attr in config.SENSITIVE_ATTRS:
        _, s = metrics.fairness_report(test.assign(_y=y, _p=p), attr, "_y", "_p", thr, task.kind)
        fair &= s["passed"]
    return {**{k: float(v) for k, v in m.items()}, "fairness_passed": fair}


def promote(task_key: str, force: bool = False) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    config.set_experiment(task)
    client, name = MlflowClient(), config.registered_name(task)
    champ, chall = _version(client, name, config.CHAMPION), _version(client, name, config.CHALLENGER)
    if chall is None:
        raise SystemExit(f"No {config.CHALLENGER} alias on {name}; train one first.")
    if champ is not None and champ.version == chall.version:
        decision = {"promoted": False, "reason": "challenger is already champion", "version": chall.version}
        print(json.dumps(decision, indent=2)); return decision

    pm = task.primary_metric
    c_scores = holdout_scores(f"models:/{name}@{config.CHALLENGER}", task)
    k_scores = holdout_scores(f"models:/{name}@{config.CHAMPION}", task) if champ else None
    beats = k_scores is None or c_scores[pm] > k_scores[pm] + MIN_DELTA.get(pm, 0.0)   # ties keep the champion
    ok = force or (beats and c_scores["fairness_passed"])
    reason = ("forced" if force and not (beats and c_scores["fairness_passed"]) else
              "no champion yet" if k_scores is None else
              f"{pm}: challenger {c_scores[pm]:.4f} vs champion {k_scores[pm]:.4f}; "
              f"fairness {'passed' if c_scores['fairness_passed'] else 'FAILED'}")

    with mlflow.start_run(run_name=f"promotion-v{chall.version}"):
        mlflow.set_tags({"mlops.kind": "promotion", "task": task.key, "challenger_version": chall.version,
                         "champion_version": champ.version if champ else "none", "decision": str(ok),
                         "reason": reason, "forced": str(force)})
        mlflow.log_metrics({f"challenger_{k}": float(v) for k, v in c_scores.items()})
        if k_scores:
            mlflow.log_metrics({f"champion_{k}": float(v) for k, v in k_scores.items()})

    if ok:
        if champ is not None:
            client.set_registered_model_alias(name, config.PREVIOUS, champ.version)
        client.set_registered_model_alias(name, config.CHAMPION, chall.version)
        client.set_model_version_tag(name, chall.version, "promoted_reason", reason)
    decision = {"promoted": ok, "reason": reason, "challenger_version": chall.version,
                "champion_version_before": champ.version if champ else None,
                "challenger": {k: round(v, 4) for k, v in c_scores.items() if k in (pm, "auroc", "rmse")},
                "champion": None if not k_scores else {k: round(v, 4) for k, v in k_scores.items()
                                                      if k in (pm, "auroc", "rmse")}}
    print(json.dumps(decision, indent=2))
    return decision


def rollback(task_key: str) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    client, name = MlflowClient(), config.registered_name(task)
    prev, champ = _version(client, name, config.PREVIOUS), _version(client, name, config.CHAMPION)
    if prev is None:
        raise SystemExit("No previous_champion to roll back to.")
    client.set_registered_model_alias(name, config.CHAMPION, prev.version)
    client.set_registered_model_alias(name, config.PREVIOUS, champ.version)
    out = {"champion": prev.version, "previous_champion": champ.version}
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "promote", "rollback"])
    ap.add_argument("--task", required=True, choices=sorted(config.TASKS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.action == "status":
        print(json.dumps(status(a.task), indent=2, default=str))
    elif a.action == "promote":
        promote(a.task, a.force)
    else:
        rollback(a.task)


if __name__ == "__main__":
    main()

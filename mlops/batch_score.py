"""Batch scoring with the registered champion (the Databricks Workflows job does the same via spark_udf).

    python -m mlops.batch_score --task ip90
    python -m mlops.batch_score --task ip90 --input mlops/outputs/sim/member_features_shifted.csv --alias challenger

Writes mlops/outputs/scores/<task>_<UTC timestamp>_v<version>.{parquet,csv} and (for the default input scored
by the champion) refreshes <task>_latest.csv,
then logs a scoring run (row count, score distribution, input path) to MLflow. Monitoring reads these files.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from mlops import config, data

SCORES_DIR = config.OUTPUT_DIR / "scores"


def score(task_key: str, input_path: str | None = None, alias: str = config.CHAMPION,
          explain: bool = True, top_n: int = 3) -> Path:
    task = config.get_task(task_key)
    config.setup_mlflow()
    config.set_experiment(task)
    name = config.registered_name(task)
    mv = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")

    src = Path(input_path) if input_path else config.FEATURES_PATH
    df = data.load_features(src)
    out = model.predict(df, params={"explain": explain, "top_n": top_n})
    ts = datetime.now(timezone.utc)
    out.insert(1, "task", task.key)
    out["model_name"], out["model_version"], out["model_alias"] = name, mv.version, alias
    out["scored_at"] = ts.isoformat(timespec="seconds")

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    stem = SCORES_DIR / f"{task.key}_{ts:%Y%m%dT%H%M%SZ}_v{mv.version}"
    out.to_parquet(stem.with_suffix(".parquet"), index=False)
    out.to_csv(stem.with_suffix(".csv"), index=False)
    if input_path is None and alias == config.CHAMPION:   # only the production batch refreshes *_latest
        out.to_csv(SCORES_DIR / f"{task.key}_latest.csv", index=False)

    with mlflow.start_run(run_name=f"batch-score-v{mv.version}"):
        mlflow.set_tags({"mlops.kind": "batch_scoring", "task": task.key, "model_version": mv.version,
                         "alias": alias, "input": str(src), "output": str(stem.with_suffix(".parquet"))})
        q = out.risk_score.quantile([0.5, 0.9, 0.95, 0.99])
        mlflow.log_metrics({"rows": len(out), "score_mean": out.risk_score.mean(),
                            **{f"score_p{int(k*100)}": v for k, v in q.items()}})
        if "risk_tier" in out:
            mlflow.log_metrics({f"tier_{k}_n": int(v) for k, v in out.risk_tier.value_counts().items()})
    print(json.dumps({"rows": len(out), "model_version": mv.version, "alias": alias,
                      "output": str(stem.with_suffix(".parquet"))}, indent=2))
    return stem.with_suffix(".parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(config.TASKS))
    ap.add_argument("--input", help="feature file (.csv/.parquet); default data/features/member_features.csv")
    ap.add_argument("--alias", default=config.CHAMPION)
    ap.add_argument("--no-explain", action="store_true", help="skip SHAP drivers (faster)")
    ap.add_argument("--top-n", type=int, default=3)
    a = ap.parse_args()
    score(a.task, a.input, a.alias, not a.no_explain, a.top_n)


if __name__ == "__main__":
    main()

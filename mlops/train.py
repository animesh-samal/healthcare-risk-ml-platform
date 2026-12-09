"""Train -> evaluate -> log -> register as challenger.

    python -m mlops.train --task ip90                                   # placeholder LightGBM
    python -m mlops.train --task ip90 --trainer models.readmission:train  # models-thread trainer

Everything a later step needs is logged on the run: metrics (test + valid), fairness tables, a
calibration plot, global SHAP importance, the pyfunc model, and monitoring/reference.parquet
(training features + scores) that drift monitoring compares against.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import warnings
from pathlib import Path

import cloudpickle
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature, infer_signature
from mlflow.types import ColSpec, ParamSchema, ParamSpec, Schema
from mlflow.tracking import MlflowClient

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message=".*(eval_set|shap values output|highly fragmented).*")
import matplotlib.pyplot as plt  # noqa: E402

from mlops import config, data, metrics  # noqa: E402
from mlops.pyfunc_model import RiskModel  # noqa: E402
from mlops.trainers import load_trainer  # noqa: E402

PIP_REQS = ["mlflow", "lightgbm", "shap", "scikit-learn", "pandas", "numpy", "pyarrow", "cloudpickle"]


def pinned_requirements(extra=()):
    from importlib.metadata import version
    out = []
    for p in [*PIP_REQS, *extra]:
        try:
            out.append(f"{p}=={version(p)}")
        except Exception:
            out.append(p)
    return out


def build_signature(train_df: pd.DataFrame, output_example: pd.DataFrame, features: list[str]) -> ModelSignature:
    """Lenient input schema: every column optional (missing -> NaN). Types follow the feature table:
    integer columns are long, float columns double, gender/ethnicity string. MLflow will not cast an
    integer column to double, so clients must send floats (e.g. 0.0) for double columns."""
    def typ(f):
        if f in config.CATEGORICAL:
            return "string"
        return "long" if pd.api.types.is_integer_dtype(train_df[f]) else "double"
    cols = [ColSpec("string", config.ID_COL, required=False)]
    cols += [ColSpec(typ(f), f, required=False) for f in features]
    out_sig = infer_signature(output_example)
    params = ParamSchema([ParamSpec("top_n", "integer", 3), ParamSpec("explain", "boolean", True)])
    return ModelSignature(inputs=Schema(cols), outputs=out_sig.inputs, params=params)


def evaluate(task, y, p):
    return (metrics.classification_metrics(y, p, task.top_k_frac) if task.kind == "classification"
            else metrics.regression_metrics(y, p, task.top_k_frac))


def calibration_plot(y, p, path):
    t = metrics.calibration_table(y, p)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    lim = max(t.mean_pred.max(), t.observed.max()) * 1.05
    ax.plot([0, lim], [0, lim], ls="--", c="grey", lw=1)
    ax.plot(t.mean_pred, t.observed, "o-")
    ax.set(xlabel="Mean predicted", ylabel="Observed rate", title="Calibration (test, deciles)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def run(task_key: str, trainer_spec: str = "placeholder", run_name: str | None = None,
        set_champion_if_missing: bool = True, extra_pip=()) -> dict:
    task = config.get_task(task_key)
    config.setup_mlflow()
    config.set_experiment(task)
    trainer = load_trainer(trainer_spec)

    df = data.load_training_frame(task)
    feats = data.feature_columns(df, task.exclude_features)
    levels = data.category_levels(df)
    parts = {s: df[df.split == s].copy() for s in ("train", "valid", "test")}
    X = {s: data.preprocess(d, feats, levels) for s, d in parts.items()}
    y = {s: d[task.label].to_numpy() for s, d in parts.items()}

    with mlflow.start_run(run_name=run_name or f"{task.key}-{trainer_spec.split(':')[0]}") as run:
        mlflow.set_tags({"task": task.key, "label": task.label, "trainer": trainer_spec,
                         "split": "md5(member_id)%100: <60 train, <80 valid, else test",
                         "data.features": str(config.FEATURES_PATH)})
        res = trainer(X["train"], y["train"], X["valid"], y["valid"], task)
        est, params = res if isinstance(res, tuple) else (res, None)
        if params is None and hasattr(est, "get_params"):
            params = est.get_params()
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_params({"n_features": len(feats), "n_train": len(y["train"]), "n_valid": len(y["valid"]),
                           "n_test": len(y["test"])})

        predict = (lambda Z: est.predict_proba(Z)[:, 1]) if task.kind == "classification" else est.predict
        p = {s: np.asarray(predict(X[s]), float) for s in X}
        test_m = evaluate(task, y["test"], p["test"])
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_m.items()})
        mlflow.log_metrics({f"valid_{k}": float(v) for k, v in evaluate(task, y["valid"], p["valid"]).items()})

        cfg = {"task": task.key, "label": task.label, "kind": task.kind, "features": feats,
               "category_levels": levels, "trainer": trainer_spec}
        if task.kind == "classification":
            cfg["tier_cutoffs"] = {"high": float(np.quantile(p["valid"], 1 - task.top_k_frac)),
                                   "medium": float(np.quantile(p["valid"], 0.80))}
            threshold = cfg["tier_cutoffs"]["high"]
        else:
            threshold = float(np.quantile(p["valid"], 1 - task.top_k_frac))

        # fairness on test at the outreach threshold
        fair_df = parts["test"].assign(_y=y["test"], _p=p["test"])
        fair_tables, fair_pass = [], True
        for attr in config.SENSITIVE_ATTRS:
            tbl, summ = metrics.fairness_report(fair_df, attr, "_y", "_p", threshold, task.kind)
            fair_tables.append(tbl)
            fair_pass &= summ["passed"]
            mlflow.log_metrics({f"fairness_{attr}_{k}": float(v) for k, v in summ.items()
                                if isinstance(v, (int, float, bool))})
        mlflow.log_metric("fairness_passed", float(fair_pass))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pd.concat(fair_tables).to_csv(td / "fairness_test.csv", index=False)
            mlflow.log_artifact(str(td / "fairness_test.csv"), "evaluation")
            if task.kind == "classification":
                calibration_plot(y["test"], p["test"], td / "calibration.png")
                mlflow.log_artifact(str(td / "calibration.png"), "evaluation")

            with open(td / "estimator.pkl", "wb") as f:
                cloudpickle.dump(est, f)
            (td / "model_config.json").write_text(json.dumps(cfg, indent=2))
            raw_train = parts["train"][[config.ID_COL, *feats]]
            raw_train.sample(min(200, len(raw_train)), random_state=0).to_parquet(td / "background.parquet")

            # reference profile for drift monitoring (training features + training scores)
            ref = parts["train"][[config.ID_COL, *feats]].assign(risk_score=p["train"])
            ref.to_parquet(td / "reference.parquet")
            mlflow.log_artifact(str(td / "reference.parquet"), "monitoring")

            artifacts = {k: str(td / v) for k, v in [("estimator", "estimator.pkl"),
                         ("model_config", "model_config.json"), ("background", "background.parquet")]}
            example = parts["test"][[config.ID_COL, *feats]].head(3)

            # build the output example by running the wrapper once locally
            wrapper = RiskModel()
            wrapper.load_context(type("Ctx", (), {"artifacts": artifacts})())
            out_example = wrapper.predict(None, example)

            # global SHAP importance (mean |SHAP| on a test sample)
            n_shap = 500 if wrapper._get_explainer()[0] == "tree" else 100   # agnostic SHAP is slow
            sample = X["test"].sample(min(n_shap, len(X["test"])), random_state=0)
            sv = wrapper._shap_values(sample)
            imp = (pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)})
                   .sort_values("mean_abs_shap", ascending=False))
            imp.to_csv(td / "shap_importance.csv", index=False)
            fig, ax = plt.subplots(figsize=(6, 5))
            top = imp.head(15)[::-1]
            ax.barh(top.feature, top.mean_abs_shap); ax.set_xlabel("mean |SHAP|"); ax.set_title("Top drivers")
            fig.tight_layout(); fig.savefig(td / "shap_importance.png", dpi=120); plt.close(fig)
            for fn in ("shap_importance.csv", "shap_importance.png"):
                mlflow.log_artifact(str(td / fn), "evaluation")

            reg_name = config.registered_name(task)
            info = mlflow.pyfunc.log_model(
                name="model", python_model=RiskModel(), artifacts=artifacts,
                code_paths=[str(config.MLOPS_DIR)], signature=build_signature(df, out_example, feats),
                input_example=example, pip_requirements=pinned_requirements(extra_pip),
                registered_model_name=reg_name,
                metadata={"task": task.key, "primary_metric": task.primary_metric})

        version = str(info.registered_model_version)
        client = MlflowClient()
        primary = float(test_m[task.primary_metric])
        for k, v in {"task": task.key, "trainer": trainer_spec, "run_id": run.info.run_id,
                     f"test_{task.primary_metric}": f"{primary:.5f}", "fairness_passed": str(fair_pass)}.items():
            client.set_model_version_tag(reg_name, version, k, v)
        client.set_registered_model_alias(reg_name, config.CHALLENGER, version)
        bootstrapped = False
        if set_champion_if_missing:
            try:
                client.get_model_version_by_alias(reg_name, config.CHAMPION)
            except Exception:
                client.set_registered_model_alias(reg_name, config.CHAMPION, version)
                bootstrapped = True

    result = {"task": task.key, "model": reg_name, "version": version, "run_id": run.info.run_id,
              "test_metrics": {k: round(float(v), 4) for k, v in test_m.items()},
              "fairness_passed": fair_pass, "champion_bootstrapped": bootstrapped}
    print(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(config.TASKS))
    ap.add_argument("--trainer", default="placeholder", help="'placeholder' or module:function")
    ap.add_argument("--run-name")
    ap.add_argument("--extra-pip", nargs="*", default=[], help="extra packages the trainer's model needs at inference")
    a = ap.parse_args()
    run(a.task, a.trainer, a.run_name, extra_pip=a.extra_pip)


if __name__ == "__main__":
    main()

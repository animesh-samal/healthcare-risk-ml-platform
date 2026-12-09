"""Training plug-in contract + the placeholder LightGBM trainer.

Any training code (e.g. the models thread's code in healthcare_mock_data/models/) plugs in by exposing:

    def train(X_train, y_train, X_valid, y_valid, task) -> estimator | (estimator, params_dict)

  * X_* are pandas DataFrames already passed through mlops.data.preprocess
    (gender/ethnicity are pandas categoricals, everything else float64, NaNs kept).
  * task is an mlops.config.TaskSpec (task.kind is "classification" or "regression").
  * The estimator must be picklable (cloudpickle) and expose predict_proba (classification) or
    predict (regression), sklearn-style. Wrap anything else (PyTorch, FT-Transformer...) in a small
    class with those methods.
  * Return (estimator, params) to have params logged to MLflow; otherwise estimator.get_params() is tried.
  * SHAP: tree models (LightGBM/XGBoost/sklearn trees) get exact TreeExplainer drivers. Other models
    fall back to a model-agnostic permutation explainer over a stored background sample (slower).
    A trainer can attach estimator.shap_explainer_factory = lambda est, background: explainer to override.

Select a trainer on the CLI with --trainer module:function, e.g.
    python -m mlops.train --task ip90 --trainer models.readmission_lgbm:train
"""
from __future__ import annotations

import importlib
import sys

from mlops.config import PROJECT_ROOT


def placeholder_lgbm(X_train, y_train, X_valid, y_valid, task):
    """Deliberately simple LightGBM so the MLOps loop runs before the real models land."""
    import lightgbm as lgb

    params = dict(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=42, verbose=-1)
    if task.kind == "classification":
        est = lgb.LGBMClassifier(**params)
        metric = "average_precision"
    else:
        est = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, **params)
        metric = "tweedie"
    est.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric=metric,
            callbacks=[lgb.early_stopping(100, verbose=False)])
    params["best_iteration"] = est.best_iteration_
    return est, params


def load_trainer(spec: str):
    """Resolve 'module:function'. 'placeholder' is the built-in LightGBM."""
    if spec in ("placeholder", "placeholder_lgbm"):
        return placeholder_lgbm
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))     # so models.* in healthcare_mock_data/models/ imports
    module, _, fn = spec.partition(":")
    return getattr(importlib.import_module(module), fn or "train")

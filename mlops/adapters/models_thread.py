"""Adapter: register the models thread's saved champions (healthcare_mock_data/models/output/artifacts/<target>/)
through the MLOps flow, without retraining them.

    python -m mlops.train --task ip90 --trainer mlops.adapters.models_thread:ip_admit_90d --extra-pip xgboost joblib
    python -m mlops.registry promote --task ip90

It works as a "trainer" that ignores the training data and returns the already-trained champion, so the
usual path still runs: holdout evaluation, fairness, SHAP importance, pyfunc logging, registry, challenger
alias, then the promotion gate against the current champion.

Scoring reproduces models/predict.py:score_frame (booster at best_iteration, then the Platt calibrator for
binary targets or the mean-balancing scale for cost). SHAP drivers come from the booster's exact TreeSHAP
contributions (pred_contrib), in log-odds before calibration, matching models/output/drivers.parquet.
Needs the snapshot with months_enrolled and plan_type (models/output/cohorts/scoring.parquet, the default
FEATURES_PATH when it exists).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from mlops.config import MODELS_OUTPUT

ARTIFACTS = MODELS_OUTPUT / "artifacts"          # follows HC_DATA_VERSION (output/ or output_v2/)


class ModelsThreadChampion:
    def __init__(self, target: str):
        art = ARTIFACTS / target
        self.info = json.loads((art / "model_info.json").read_text())
        self.kind = self.info["champion"]
        if self.kind == "lightgbm":
            import lightgbm as lgb
            self.booster = lgb.Booster(model_file=str(art / "lightgbm.txt"))
        elif self.kind == "xgboost":
            import xgboost as xgb
            self.booster = xgb.Booster()
            self.booster.load_model(str(art / "xgboost.json"))
        else:
            raise ValueError(f"champion kind {self.kind!r} not supported by the adapter yet")
        cal = art / "calibrator.joblib"
        calib = self.info.get("calibration")
        if isinstance(calib, dict):                      # cost: {"scale": x} mean balancing
            self.calibrator = calib
        else:
            self.calibrator = joblib.load(cal) if cal.exists() else None
        self.features = self.info["features"]

    # same encoding as models/predict.py:score_frame
    def _X(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X.reindex(columns=self.features).copy()
        for c, cats in self.info["categories"].items():
            Z[c] = pd.Categorical(Z[c].astype(object), categories=cats)
        num = [c for c in self.features if c not in self.info["categories"]]
        Z[num] = Z[num].astype(float)
        return Z

    def _booster_predict(self, Z, contrib=False):
        n = self.info["best_iteration"]
        if self.kind == "lightgbm":
            return self.booster.predict(Z, num_iteration=n, pred_contrib=contrib)
        import xgboost as xgb
        d = xgb.DMatrix(Z, enable_categorical=True)
        return (self.booster.predict(d, pred_contribs=True, iteration_range=(0, n + 1)) if contrib
                else self.booster.predict(d, iteration_range=(0, n + 1)))

    def _score(self, X):
        p = self._booster_predict(self._X(X))
        if isinstance(self.calibrator, dict):
            return p * self.calibrator["scale"]
        if self.calibrator is not None:
            q = np.clip(p, 1e-6, 1 - 1e-6)
            return self.calibrator.predict_proba(np.log(q / (1 - q)).reshape(-1, 1))[:, 1]
        return p

    def predict_proba(self, X):
        p = self._score(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self._score(X)

    def get_params(self):
        return {"source": "models/output/artifacts/" + self.info["target"], "champion": self.kind,
                "model_version": self.info.get("model_version"), "best_iteration": self.info["best_iteration"],
                "calibration": str(self.info.get("calibration", self.info.get("calibrated")))}

    def shap_explainer_factory(self, est, background):
        return _ContribExplainer(self)


class _ContribExplainer:
    """Exact TreeSHAP via the booster, re-ordered to the caller's column order (0 for unused columns)."""
    def __init__(self, m: ModelsThreadChampion):
        self.m = m

    def __call__(self, X: pd.DataFrame):
        c = self.m._booster_predict(self.m._X(X), contrib=True)[:, :-1]
        pos = {f: i for i, f in enumerate(self.m.features)}
        out = np.zeros((len(X), X.shape[1]))
        for j, col in enumerate(X.columns):
            if col in pos:
                out[:, j] = c[:, pos[col]]
        return SimpleNamespace(values=out)


def _trainer(target):
    def train(X_train, y_train, X_valid, y_valid, task):
        m = ModelsThreadChampion(target)
        return m, m.get_params()
    train.__name__ = target
    return train


ip_admit_90d = _trainer("ip_admit_90d")
ed_visit_90d = _trainer("ed_visit_90d")
readmit_30d = _trainer("readmit_30d")     # needs a readmission task + labels; not wired in v1
cost_12mo = _trainer("cost_12mo")         # needs a 12-month cost task + labels; not wired in v1

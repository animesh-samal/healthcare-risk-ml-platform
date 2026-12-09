"""MLflow pyfunc wrapper: raw member feature rows in -> risk score, tier and top SHAP drivers out.

The same logged model serves batch scoring (mlflow.pyfunc.load_model), REST (mlflow models serve,
Databricks Model Serving) and the UI/RAG copilot, so the output contract lives here:

    member_id      passthrough (if present in the input)
    risk_score     probability (classification) or predicted amount (regression)
    risk_tier      "high" / "medium" / "low" from validation-set percentile cut-offs (classification only)
    driver_{i}_feature, driver_{i}_value, driver_{i}_impact   top-N SHAP contributions, i = 1..N
    drivers_json   same drivers as a JSON list (handy for the UI and the LLM brief)

Impact is the SHAP value (log-odds for LightGBM classifiers, prediction units otherwise); positive raises risk.
Inference params (optional, per request): top_n (int, default 3), explain (bool, default True).
"""
from __future__ import annotations

import json
import warnings

import cloudpickle
import numpy as np
import pandas as pd
import mlflow.pyfunc

warnings.filterwarnings("ignore", message=".*shap values output has changed.*")


class RiskModel(mlflow.pyfunc.PythonModel):
    # predict() takes/returns pandas frames; schema comes from the explicit signature logged in train.py

    def load_context(self, context):
        from mlops.data import preprocess  # shipped via code_paths
        self._preprocess = preprocess
        with open(context.artifacts["estimator"], "rb") as f:
            self.est = cloudpickle.load(f)
        with open(context.artifacts["model_config"]) as f:
            self.cfg = json.load(f)
        self.background = pd.read_parquet(context.artifacts["background"])
        self._explainer = None

    # ---- SHAP -------------------------------------------------------------------------------
    def _get_explainer(self):
        if self._explainer is not None:
            return self._explainer
        import shap
        bg = self._preprocess(self.background, self.cfg["features"], self.cfg["category_levels"])
        factory = getattr(self.est, "shap_explainer_factory", None)
        if factory is not None:
            self._explainer = ("custom", factory(self.est, bg))
            return self._explainer
        try:
            model = getattr(self.est, "booster_", self.est)      # LightGBM sklearn API -> Booster
            self._explainer = ("tree", shap.TreeExplainer(model))
        except Exception:
            # Model-agnostic fallback. SHAP's maskers need a numeric matrix, so categoricals travel as codes
            # and are decoded back before calling the model. Background is subsampled to keep it tractable.
            bg_num = self._encode(bg.sample(min(50, len(bg)), random_state=0))
            fn = lambda a: self._raw_predict(self._decode(a))  # noqa: E731
            self._explainer = ("agnostic", shap.PermutationExplainer(fn, bg_num.to_numpy()))
        return self._explainer

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cfg["category_levels"]:
            if c in X:
                X[c] = X[c].cat.codes.replace(-1, np.nan).astype(float)
        return X.astype(float)

    def _decode(self, a) -> pd.DataFrame:
        X = pd.DataFrame(np.asarray(a, dtype=float), columns=self.cfg["features"])
        for c, levels in self.cfg["category_levels"].items():
            if c in X:
                codes = X[c].fillna(-1).round().astype(int)
                X[c] = pd.Categorical.from_codes(codes, categories=levels)
        return X

    def _shap_values(self, X: pd.DataFrame) -> np.ndarray:
        kind, ex = self._get_explainer()
        if kind == "tree":
            sv = ex.shap_values(X)
        elif kind == "agnostic":
            sv = ex(self._encode(X).to_numpy(), silent=True).values
        else:
            sv = ex(X).values
        if isinstance(sv, list):          # older shap: one array per class
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # (n, features, classes)
            sv = sv[..., -1]
        return sv

    # ---- prediction -------------------------------------------------------------------------
    def _raw_predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.cfg["kind"] == "classification":
            return self.est.predict_proba(X)[:, 1]
        return np.asarray(self.est.predict(X), dtype=float)

    def _tier(self, s: np.ndarray):
        cuts = self.cfg.get("tier_cutoffs")
        if not cuts:
            return None
        return np.where(s >= cuts["high"], "high", np.where(s >= cuts["medium"], "medium", "low"))

    def predict(self, context, model_input, params=None):
        params = params or {}
        top_n = int(params.get("top_n", 3))
        explain = bool(params.get("explain", True))
        df = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame(model_input)
        X = self._preprocess(df, self.cfg["features"], self.cfg["category_levels"])
        score = self._raw_predict(X)

        out = pd.DataFrame(index=df.index)
        if "member_id" in df:
            out["member_id"] = df["member_id"].astype(str).values
        out["risk_score"] = score
        tier = self._tier(score)
        if tier is not None:
            out["risk_tier"] = tier
        if not explain or top_n <= 0:
            return out.reset_index(drop=True)

        sv = self._shap_values(X)
        names = np.array(self.cfg["features"])
        order = np.argsort(-sv, axis=1)[:, :top_n]       # drivers that push risk UP, largest first
        raw_vals = df.reindex(columns=self.cfg["features"])
        drivers_json = []
        for i in range(top_n):
            idx = order[:, i]
            out[f"driver_{i+1}_feature"] = names[idx]
            out[f"driver_{i+1}_value"] = [_fmt(raw_vals.iat[r, j]) for r, j in enumerate(idx)]
            out[f"driver_{i+1}_impact"] = np.round(sv[np.arange(len(sv)), idx], 4)
        for r in range(len(out)):
            drivers_json.append(json.dumps([
                {"feature": out.iat[r, out.columns.get_loc(f"driver_{i+1}_feature")],
                 "value": out.iat[r, out.columns.get_loc(f"driver_{i+1}_value")],
                 "impact": float(out.iat[r, out.columns.get_loc(f"driver_{i+1}_impact")])}
                for i in range(top_n)]))
        out["drivers_json"] = drivers_json
        return out.reset_index(drop=True)


def _fmt(v):
    """Driver values go out as strings so numeric and categorical drivers share one column type."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)

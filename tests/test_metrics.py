"""The dashboard re-implements its metrics in plain numpy (no scikit-learn on Streamlit Cloud). Check them against
scikit-learn, and check the drift and cost metrics the MLOps layer and models report."""
import sys

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from conftest import ROOT

sys.path.insert(0, str(ROOT / "ui"))
sys.path.insert(0, str(ROOT / "models"))
from riskui import metrics as ui_metrics          # noqa: E402
from mlops.metrics import psi                     # noqa: E402
import metrics as model_metrics                   # noqa: E402  (models/metrics.py)


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.1
    p = np.clip(0.1 + 0.15 * y + rng.normal(0, 0.1, 5000), 0, 1).round(2)     # rounded: lots of ties
    return y.astype(int), p


def test_ui_auroc_matches_sklearn(scores):
    y, p = scores
    assert ui_metrics.auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


def test_ui_average_precision_matches_sklearn_without_ties():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.2).astype(int)
    p = rng.random(3000) + 0.3 * y
    assert ui_metrics.average_precision(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-9)


def test_ui_brier_and_nan_handling(scores):
    y, p = scores
    assert ui_metrics.brier(y, p) == pytest.approx(brier_score_loss(y, p))
    yn, pn = y.astype(float), p.copy()
    yn[:10], pn[10:20] = np.nan, np.nan
    assert ui_metrics.auroc(yn, pn) == pytest.approx(roc_auc_score(y[20:], p[20:]))


def test_ui_capture_and_precision_at_top(scores):
    y, p = scores
    k = int(round(len(y) * 0.05))
    top = np.argsort(-p)[:k]
    assert ui_metrics.precision_at(y, p, 0.05) == pytest.approx(y[top].mean())


def test_gini_perfect_random_and_reversed():
    rng = np.random.default_rng(2)
    y = rng.gamma(0.5, 1000, 4000)
    assert model_metrics.gini(y, y) == pytest.approx(1.0)
    assert model_metrics.gini(y, -y) < -0.9
    assert abs(model_metrics.gini(y, rng.random(4000))) < 0.05
    assert ui_metrics.gini(y, y) == pytest.approx(1.0)


def test_psi_stable_vs_shifted():
    rng = np.random.default_rng(3)
    ref = rng.normal(0, 1, 20000)
    assert psi(ref, rng.normal(0, 1, 20000)) < 0.01
    assert psi(ref, rng.normal(1, 1, 20000)) > 0.25
    assert psi(["a"] * 50 + ["b"] * 50, ["a"] * 90 + ["b"] * 10) > 0.25

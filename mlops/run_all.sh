#!/usr/bin/env bash
# End-to-end local demo of the MLOps loop with the placeholder LightGBM. Run from anywhere:
#   python3 -m venv .venv && .venv/bin/pip install -r mlops/requirements.txt
#   PYTHON=.venv/bin/python bash mlops/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."                       # healthcare_mock_data/
PY="${PYTHON:-python}"
step() { printf '\n=== %s ===\n' "$*"; }

step "1. Train champions (placeholder LightGBM) for ip90, ed90, cost90"
for t in ip90 ed90 cost90; do $PY -m mlops.train --task "$t"; done

step "2. Train a challenger with a different plug-in trainer (logistic regression) and run the promotion gate"
$PY -m mlops.train --task ip90 --trainer mlops.examples.logreg_trainer:train
$PY -m mlops.registry promote --task ip90
$PY -m mlops.registry status --task ip90 | head -20

if [ -f models/output/artifacts/ip_admit_90d/model_info.json ]; then
  step "2b. Register the models thread's saved champions as challengers and run the gate"
  $PY -m mlops.train --task ip90 --trainer mlops.adapters.models_thread:ip_admit_90d --extra-pip xgboost joblib
  $PY -m mlops.registry promote --task ip90
  $PY -m mlops.train --task ed90 --trainer mlops.adapters.models_thread:ed_visit_90d --extra-pip xgboost joblib
  $PY -m mlops.registry promote --task ed90
fi

step "3. Batch score with the champion (risk score, tier, top-3 SHAP drivers)"
for t in ip90 ed90 cost90; do $PY -m mlops.batch_score --task "$t"; done

step "4. Monitor the current batch (no drift expected: same snapshot as training)"
$PY -m mlops.monitor --task ip90
$PY -m mlops.retrain --task ip90 --dry-run

step "5. Simulate next month's shifted population, score it, monitor without labels, let the trigger retrain"
$PY -m mlops.simulate_drift
$PY -m mlops.batch_score --task ip90 --input mlops/outputs/sim/member_features_shifted.csv --no-explain
SHIFTED=$(ls -t mlops/outputs/scores/ip90_2*.parquet | head -1)
$PY -m mlops.monitor --task ip90 --features mlops/outputs/sim/member_features_shifted.csv --scores "$SHIFTED" --no-labels
$PY -m mlops.retrain --task ip90

step "6. REST serving: start mlflow models serve, call it, stop it"
PYTHON="$PY" bash mlops/serve.sh ip90 5001 champion > mlops/outputs/serve.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; pkill -f "mlflow models serve" 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do curl -sf http://127.0.0.1:5001/ping >/dev/null && break; sleep 1; done
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost $PY -m mlops.rest_client --task ip90 --port 5001 --n 2

step "Done. Browse runs with: $PY -m mlflow ui --backend-store-uri sqlite:///mlops/store/mlflow.db"

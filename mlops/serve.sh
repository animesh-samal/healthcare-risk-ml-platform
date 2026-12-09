#!/usr/bin/env bash
# Local REST serving of a registered model alias:  bash mlops/serve.sh [task] [port] [alias]
#   e.g. bash mlops/serve.sh ip90 5001 champion
#   then: python -m mlops.rest_client --task ip90 --port 5001
# Uses the python/mlflow on PATH (activate your venv first) or set PYTHON=/path/to/python.
# Databricks equivalent: mlops/databricks/serving_endpoint.py (Model Serving endpoint on the UC alias).
set -euo pipefail
cd "$(dirname "$0")/.."                              # healthcare_mock_data/
TASK="${1:-ip90}"; PORT="${2:-5001}"; ALIAS="${3:-champion}"
PY="${PYTHON:-python}"
read -r URI NAME < <($PY -c "
from mlops import config
uri = config.setup_mlflow(); print(uri, config.registered_name(config.get_task('$TASK')))")
export MLFLOW_TRACKING_URI="$URI" MLFLOW_REGISTRY_URI="$URI" MLFLOW_DISABLE_AGENT_HINT=1
echo "Serving models:/$NAME@$ALIAS on http://127.0.0.1:$PORT/invocations"
# --env-manager local reuses this Python env. Use 'virtualenv' or 'uv' to build an isolated env from the
# model's pinned requirements.txt (closer to what Databricks Model Serving does).
exec $PY -m mlflow models serve -m "models:/$NAME@$ALIAS" -h 127.0.0.1 -p "$PORT" --env-manager local

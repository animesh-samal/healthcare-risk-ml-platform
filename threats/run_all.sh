#!/usr/bin/env bash
# End-to-end: generate data -> features -> train/evaluate/register -> email model -> live stream run -> parity check.
# About 4 minutes on 4 CPUs. Run from anywhere; PYTHON defaults to python3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" MLFLOW_DISABLE_AGENT_HINT=1
# no cd: PYTHONPATH is enough, and some network mounts break os.getcwd() for MLflow
$PY -m threats.generate_events --scale 5
$PY -m threats.build_features
$PY -m threats.train_stream_models
$PY -m threats.tune_rate_monitor
$PY -m threats.email_threats.generate_emails
$PY -m threats.email_threats.train_email
$PY -m threats.stream.detector --rate 5000 --log-mlflow          # in-process bus; add --bootstrap host:9092 for Kafka
$PY -m threats.check_parity
echo "Reports: threats/outputs/{stream_eval,email_eval}.md, stream_run_*.json, alerts.jsonl"

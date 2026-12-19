"""Paths, time splits and MLflow wiring for the threats module.

MLflow reuses the platform's MLOps layer (mlops/config.py): same tracking/registry target (MLOPS_TARGET=local|databricks),
same store, same champion/challenger aliases. Threat experiments and registered models get a `threat_` prefix so they
never mix with the care-management risk models.
"""
from __future__ import annotations

import os
from pathlib import Path

THREATS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THREATS_DIR.parent
DATA_DIR = Path(os.environ.get("THREATS_DATA_DIR", THREATS_DIR / "data"))
ARTIFACT_DIR = Path(os.environ.get("THREATS_ARTIFACT_DIR", THREATS_DIR / "artifacts"))
OUTPUT_DIR = Path(os.environ.get("THREATS_OUTPUT_DIR", THREATS_DIR / "outputs"))
RAW_DIR = PROJECT_ROOT / "data" / "raw"

EVENTS_PATH = DATA_DIR / "portal_events.parquet"       # what the stream carries (no labels)
TRUTH_PATH = DATA_DIR / "event_truth.parquet"          # event_id -> label, campaign_id (evaluation only)
CAMPAIGNS_PATH = DATA_DIR / "campaigns.csv"
FEATURES_PATH = DATA_DIR / "event_features.parquet"
REFERENCE_PATH = DATA_DIR / "reference.json"            # caseloads, provider bank accounts, usernames (the "CMDB")
EMAILS_PATH = DATA_DIR / "emails.parquet"
# Care managers' caseloads come from the platform's ip90 risk tiers when this file exists (it is produced by
# mlops/run_all.sh and not committed); otherwise a random 20% of members. The two give different event streams.
CASELOAD_SCORES_PATH = Path(os.environ.get("THREATS_CASELOAD_SCORES",
                                           PROJECT_ROOT / "mlops" / "outputs" / "scores" / "ip90_latest.csv"))

# Simulated window: 14 days. Time-based split (no shuffling): train days 0-7, valid 8-9, test 10-13.
START = "2026-11-16T00:00:00Z"
N_DAYS = 14
TRAIN_DAYS, VALID_DAYS = 8, 2

ATTACK_TYPES = ["benign", "credential_stuffing", "password_spray", "account_takeover",
                "insider_snooping", "fraud_ring_billing"]
# Never shown to the supervised models: appears only in the test window, to measure how they handle a new variant.
NOVEL_ATTACKS = ["residential_proxy_stuffing"]

MODEL_NAMES = {
    "event_classifier": "threat_event_classifier",
    "event_anomaly": "threat_event_anomaly_iforest",
    "email_classifier": "threat_email_classifier",
}


def setup_mlflow():
    """Point MLflow at the platform store (mlops/config.py) and return the module, or None if MLflow is absent."""
    try:
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        import mlflow
        from mlops import config as mcfg
        mcfg.setup_mlflow()
        return mlflow, mcfg
    except Exception as exc:  # MLflow is optional for the detector itself
        print(f"[threats] MLflow unavailable, skipping tracking: {exc}")
        return None, None


def set_experiment(mlflow, mcfg, name: str):
    full = f"{mcfg.EXPERIMENT_ROOT}/{name}" if mcfg.TARGET == "databricks" else name
    if mcfg.TARGET == "local" and not os.environ.get("MLFLOW_TRACKING_URI") and mlflow.get_experiment_by_name(full) is None:
        mlflow.create_experiment(full, artifact_location=(mcfg.STORE_DIR / "artifacts" / full).as_uri())
    return mlflow.set_experiment(full)


def registered_name(mlflow, mcfg, key: str) -> str:
    base = MODEL_NAMES[key]
    uri = mlflow.get_registry_uri() or ""
    return f"{mcfg.UC_CATALOG}.{mcfg.UC_SCHEMA}.{base}" if uri.startswith("databricks") else base

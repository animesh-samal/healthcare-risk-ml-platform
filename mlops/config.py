"""Central MLOps configuration: where MLflow lives, which tasks exist, and how models are named.

Switch targets with one environment variable:
    MLOPS_TARGET=local       (default) SQLite tracking + registry in mlops/store/, artifacts in mlops/store/artifacts
    MLOPS_TARGET=databricks  Databricks workspace tracking + Unity Catalog registry (models named catalog.schema.model)

Other overrides (all optional):
    MLFLOW_TRACKING_URI      wins over everything (e.g. a shared MLflow server: http://mlflow:5000)
    MLOPS_STORE_DIR          local store folder (default: mlops/store)
    MLOPS_UC_CATALOG / MLOPS_UC_SCHEMA   Unity Catalog location (default: healthcare_ml / care_mgmt)
    MLOPS_EXPERIMENT_ROOT    Databricks experiment folder (default: /Shared/healthcare_ml)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import mlflow

MLOPS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MLOPS_DIR.parent                      # healthcare_mock_data/
# Feature snapshot as of the 2026-07-01 index date. Preference order (ASSUMPTION, see README):
#   1. $MLOPS_FEATURES_PATH
#   2. models/output/cohorts/scoring.parquet: the models thread's rebuild of the same snapshot. Same 101 columns
#      plus months_enrolled and plan_type, with the 8 index-spanning stays capped (leakage fix). The real
#      models need those two extra columns.
#   3. data/features/member_features.csv
# Mock-data version, shared with the models thread (models/config.py reads the same variable).
#   v1 (default): models/output/, data/features/, store mlops/store, outputs mlops/outputs
#   v2 (realistic readmission effect): models/output_v2/, store mlops/store_v2, outputs mlops/outputs_v2.
#      There is no labels.csv for v2, so ip90/ed90 use the models thread's snapshot cohort; cost90 is v1-only.
DATA_VERSION = os.environ.get("HC_DATA_VERSION", "v1").lower()
_SUFFIX = "" if DATA_VERSION == "v1" else f"_{DATA_VERSION}"
MODELS_OUTPUT = PROJECT_ROOT / "models" / f"output{_SUFFIX}"
_FEATURE_CANDIDATES = [MODELS_OUTPUT / "cohorts" / "scoring.parquet",
                       PROJECT_ROOT / "data" / "features" / "member_features.csv"]
FEATURES_PATH = Path(os.environ["MLOPS_FEATURES_PATH"]) if os.environ.get("MLOPS_FEATURES_PATH") else next(
    (p for p in _FEATURE_CANDIDATES if p.exists()), _FEATURE_CANDIDATES[-1])
LABELS_PATH = PROJECT_ROOT / "data" / "features" / "labels.csv"
OUTPUT_DIR = MLOPS_DIR / f"outputs{_SUFFIX}"                   # batch scores, monitoring reports

TARGET = os.environ.get("MLOPS_TARGET", "local").lower()
STORE_DIR = Path(os.environ.get("MLOPS_STORE_DIR", MLOPS_DIR / f"store{_SUFFIX}"))
UC_CATALOG = os.environ.get("MLOPS_UC_CATALOG", "healthcare_ml")
UC_SCHEMA = os.environ.get("MLOPS_UC_SCHEMA", "care_mgmt")
EXPERIMENT_ROOT = os.environ.get("MLOPS_EXPERIMENT_ROOT", "/Shared/healthcare_ml")

ID_COL = "member_id"
CATEGORICAL = ["gender", "ethnicity", "plan_type"]     # plan_type only when the snapshot has it
# carried in snapshots/cohorts but never model inputs (incl. the models thread's cohort label columns)
NON_FEATURES = {"index_date", "discharge_date", "split", "readmit_30d", "readmit_30d_any", "ip_admit_90d",
                "ed_visit_90d", "cost_12mo"}
COHORT_DIR = MODELS_OUTPUT / "cohorts"
SENSITIVE_ATTRS = ["gender", "ethnicity"]            # fairness slices; still model inputs (assumption, see README)

# Registry aliases. "champion" serves production; "challenger" is the latest candidate;
# "previous_champion" is kept for one-step rollback.
CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous_champion"


@dataclass(frozen=True)
class TaskSpec:
    key: str                # short name used on the CLI
    label: str              # column in labels.csv
    kind: str               # "classification" | "regression"
    model_name: str         # registry name (un-prefixed)
    primary_metric: str     # metric used for promotion decisions (higher is better)
    top_k_frac: float = 0.05  # care-management outreach capacity: top 5% of members
    exclude_features: tuple = field(default_factory=tuple)
    # Optional cohort file (models thread) holding features + label + split (train/test). When set, labels come
    # from it instead of labels.csv; its test rows are the holdout and its train rows are hash-split train/valid.
    cohort: str | None = None


TASKS = {
    "ip90": TaskSpec("ip90", "ip_admit_next_90d", "classification", "ip_admit_90d_risk", "auprc"),
    "ed90": TaskSpec("ed90", "ed_visit_next_90d", "classification", "ed_visit_90d_risk", "auprc"),
    "cost90": TaskSpec("cost90", "total_paid_next_90d", "regression", "cost_90d", "neg_rmse"),
    # Models-thread cohorts: one row per discharge (readmission) or member x index date (cost), out-of-time test.
    "readmit30": TaskSpec("readmit30", "readmit_30d", "classification", "readmit_30d_risk", "auprc",
                          cohort="readmission.parquet"),
    "cost12": TaskSpec("cost12", "cost_12mo", "regression", "cost_12mo", "neg_rmse", cohort="cost.parquet"),
}


if DATA_VERSION != "v1":
    TASKS["ip90"] = TaskSpec("ip90", "ip_admit_90d", "classification", "ip_admit_90d_risk", "auprc",
                             cohort="snapshot.parquet")
    TASKS["ed90"] = TaskSpec("ed90", "ed_visit_90d", "classification", "ed_visit_90d_risk", "auprc",
                             cohort="snapshot.parquet")
    TASKS.pop("cost90")


def setup_mlflow() -> str:
    """Point MLflow at the right tracking server + registry. Returns the tracking URI in use."""
    if os.environ.get("MLFLOW_TRACKING_URI"):
        uri = os.environ["MLFLOW_TRACKING_URI"]
        mlflow.set_tracking_uri(uri)
        if uri.startswith("databricks"):
            mlflow.set_registry_uri("databricks-uc")
        return uri
    if TARGET == "databricks":
        # Auth comes from DATABRICKS_HOST/DATABRICKS_TOKEN, ~/.databrickscfg, or the notebook context.
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
        return "databricks"
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{STORE_DIR / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return uri


def experiment_name(task: TaskSpec) -> str:
    base = f"care_mgmt_{task.key}"
    return f"{EXPERIMENT_ROOT}/{base}" if TARGET == "databricks" else base


def set_experiment(task: TaskSpec):
    name = experiment_name(task)
    if TARGET == "local" and not os.environ.get("MLFLOW_TRACKING_URI") and mlflow.get_experiment_by_name(name) is None:
        # keep artifacts next to the SQLite db so the whole store is one portable folder
        mlflow.create_experiment(name, artifact_location=(STORE_DIR / "artifacts" / name).as_uri())
    return mlflow.set_experiment(name)


def registered_name(task: TaskSpec) -> str:
    """Unity Catalog needs three-level names; the local registry uses the bare name."""
    uri = mlflow.get_registry_uri() or ""
    return f"{UC_CATALOG}.{UC_SCHEMA}.{task.model_name}" if uri.startswith("databricks") else task.model_name


def get_task(key: str) -> TaskSpec:
    if key not in TASKS:
        raise SystemExit(f"Unknown task {key!r}; choose from {sorted(TASKS)}")
    return TASKS[key]

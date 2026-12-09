# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Train with Feature Store + MLflow, register to Unity Catalog
# MAGIC One LightGBM model per target, trained on monthly snapshots and tested out-of-time:
# MAGIC
# MAGIC * train: index dates ≤ `train_last_date` (default 2026-04-01, whose 90-day window closes before the test date)
# MAGIC * test: `test_date` (default 2026-07-01)
# MAGIC
# MAGIC Features come from `gold.member_features` through a point-in-time `FeatureLookup`, so the logged model
# MAGIC carries its feature lineage and `fe.score_batch` can look features up by `member_id` + `index_date` alone.
# MAGIC Models are registered as `<catalog>.care_mgmt.<name>` with alias **challenger**; the challenger becomes
# MAGIC **champion** (old champion → **previous_champion**) only if it beats the current champion on the test set.
# MAGIC
# MAGIC Registry names and aliases match `../../mlops/config.py`. **ASSUMPTION:** this notebook is the job's default
# MAGIC trainer; the models/MLOps code can replace it (same registry names) once it reads from the feature table.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
dbutils.widgets.dropdown("target", "ip90", ["ip90", "ed90", "cost90"], "Target")
dbutils.widgets.text("train_last_date", "2026-04-01", "Last training index date")
dbutils.widgets.text("test_date", "2026-07-01", "Out-of-time test index date")
dbutils.widgets.text("experiment_root", "/Shared/healthcare_ml", "MLflow experiment folder")

TARGETS = {  # key: (label column, task, registry name, promotion metric; higher is better)
    "ip90": ("ip_admit_next_90d", "binary", "ip_admit_90d_risk", "auprc"),
    "ed90": ("ed_visit_next_90d", "binary", "ed_visit_90d_risk", "auprc"),
    "cost90": ("total_paid_next_90d", "tweedie", "cost_90d", "neg_rmse"),
}
KEY = dbutils.widgets.get("target")
LABEL, TASK, MODEL_SHORT, METRIC = TARGETS[KEY]
MODEL_NAME = fq(CATALOG, "care_mgmt", MODEL_SHORT)
TRAIN_LAST, TEST_DATE = dbutils.widgets.get("train_last_date"), dbutils.widgets.get("test_date")

# COMMAND ----------
import lightgbm as lgb
import mlflow
import numpy as np
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from mlflow import MlflowClient
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"{dbutils.widgets.get('experiment_root')}/care_mgmt_{KEY}")
fe, client = FeatureEngineeringClient(), MlflowClient()
FEATURE_TABLE = fq(CATALOG, "gold", "member_features")

labels = spark.table(fq(CATALOG, "gold", "member_labels")).select("member_id", "index_date", LABEL)
training_set = fe.create_training_set(
    df=labels,
    feature_lookups=[FeatureLookup(table_name=FEATURE_TABLE, lookup_key="member_id", timestamp_lookup_key="index_date")],
    label=LABEL,
    exclude_columns=[],
)
pdf = training_set.load_df().toPandas()
for c in ("gender", "ethnicity"):
    pdf[c] = pdf[c].astype("category")

train = pdf[pdf.index_date <= np.datetime64(TRAIN_LAST)]
test = pdf[pdf.index_date == np.datetime64(TEST_DATE)]
X_cols = [c for c in pdf.columns if c not in ("member_id", "index_date", LABEL)]
print(f"train {len(train):,} rows ({train.index_date.nunique()} snapshots), test {len(test):,} rows")

# COMMAND ----------
def evaluate(y, p):
    if TASK == "binary":
        k = max(1, int(0.05 * len(y)))
        top = np.argsort(-p)[:k]
        return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
                "precision_at_top5pct": float(np.asarray(y)[top].mean()), "base_rate": float(np.mean(y))}
    rmse = mean_squared_error(y, p) ** 0.5
    return {"rmse": rmse, "neg_rmse": -rmse, "mean_pred": float(np.mean(p)), "mean_actual": float(np.mean(y))}

params = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
mlflow.lightgbm.autolog(log_models=False)
with mlflow.start_run(run_name=f"lgbm_{KEY}") as run:
    if TASK == "binary":
        model = lgb.LGBMClassifier(objective="binary", **params).fit(train[X_cols], train[LABEL])
        p_test = model.predict_proba(test[X_cols])[:, 1]
    else:
        model = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, **params).fit(train[X_cols], train[LABEL])
        p_test = model.predict(test[X_cols])
    metrics = evaluate(test[LABEL].values, p_test)
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
    mlflow.log_params({"target": LABEL, "train_last_date": TRAIN_LAST, "test_date": TEST_DATE,
                       "feature_table": FEATURE_TABLE})
    fe.log_model(model=model, artifact_path="model", flavor=mlflow.lightgbm, training_set=training_set,
                 registered_model_name=MODEL_NAME, infer_input_example=True)
print(metrics)

# COMMAND ----------
# MAGIC %md ### Champion / challenger

# COMMAND ----------
new_version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'")
                  if v.run_id == run.info.run_id)
client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
client.set_model_version_tag(MODEL_NAME, new_version, f"test_{METRIC}", str(metrics[METRIC]))

try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_score = float(client.get_run(champ.run_id).data.metrics[f"test_{METRIC}"])
except Exception:                                   # no champion yet
    champ, champ_score = None, -np.inf

if metrics[METRIC] > champ_score:
    if champ is not None:
        client.set_registered_model_alias(MODEL_NAME, "previous_champion", champ.version)
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    decision = f"promoted v{new_version} to champion ({METRIC} {metrics[METRIC]:.4f} > {champ_score:.4f})"
else:
    decision = f"kept champion v{champ.version} ({METRIC} {champ_score:.4f} >= {metrics[METRIC]:.4f})"
print(decision)
dbutils.jobs.taskValues.set(key="decision", value=decision)

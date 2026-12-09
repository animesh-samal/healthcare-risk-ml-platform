# Databricks notebook: AD-HOC scoring of one index_date with any alias (e.g. a challenger shadow run).
# Production scoring is the Databricks thread's hcmp_batch_scoring job (fe.score_batch); this writes the
# SAME schema to the same table so the UI and monitoring see one format.
# UNTESTED in a workspace.
#
#   catalog         healthcare_ml (dev: healthcare_ml_dev)
#   features_table  <catalog>.gold.member_features   (UC feature table, keys member_id + index_date)
#   scores_table    <catalog>.gold.member_risk_scores_shadow  (default; NEVER the production table, which
#                   the worklist reads and the hcmp_batch_scoring job owns). Same schema:
#                   (member_id, index_date, target, model_name, model_version, score, score_pctile, scored_at)
#   index_date      2026-07-01
#   task            ip90 | ed90 | cost90
#   alias           champion | challenger
import sys
from datetime import datetime, timezone

import mlflow
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F


def arg(name, default):
    try:
        return dbutils.widgets.get(name)  # noqa: F821  (Databricks notebook global)
    except Exception:
        for a in sys.argv[1:]:
            if a.startswith(f"--{name}="):
                return a.split("=", 1)[1]
        return default


TASK = arg("task", "ip90")
ALIAS = arg("alias", "champion")
CATALOG = arg("catalog", "healthcare_ml")
SCHEMA = "care_mgmt"                       # models live in <catalog>.care_mgmt
INDEX_DATE = arg("index_date", "2026-07-01")
FEATURES = arg("features_table", f"{CATALOG}.gold.member_features")
SCORES = arg("scores_table", f"{CATALOG}.gold.member_risk_scores_shadow")
assert not SCORES.endswith(".member_risk_scores"), "production scores are written only by hcmp_batch_scoring"
MODEL_NAMES = {"ip90": "ip_admit_90d_risk", "ed90": "ed_visit_90d_risk", "cost90": "cost_90d"}

mlflow.set_registry_uri("databricks-uc")
name = f"{CATALOG}.{SCHEMA}.{MODEL_NAMES[TASK]}"
version = MlflowClient().get_model_version_by_alias(name, ALIAS).version
model_uri = f"models:/{name}/{version}"          # pin the resolved version so the whole run uses one model

from pyspark.sql.window import Window

df = spark.table(FEATURES).where(F.col("index_date") == F.lit(INDEX_DATE))  # noqa: F821
# result_type omitted -> MLflow uses the model's output signature and returns a struct column.
# explain=False: the score table has no driver columns (drivers come from serving / the RAG copilot).
udf = mlflow.pyfunc.spark_udf(spark, model_uri, env_manager="virtualenv",  # noqa: F821
                              params={"explain": False})
feature_cols = [c for c in df.columns if c != "index_date"]
target = {"ip90": "ip_admit_90d", "ed90": "ed_visit_90d", "cost90": "cost_90d"}[TASK]
scored = (df.withColumn("pred", udf(F.struct(*[F.col(c) for c in feature_cols])))
            .select("member_id", "index_date", F.col("pred.risk_score").alias("score"))
            .withColumn("score_pctile", F.percent_rank().over(Window.orderBy("score")))
            .withColumn("target", F.lit(target))
            .withColumn("model_name", F.lit(name))
            .withColumn("model_version", F.lit(str(version)))
            .withColumn("model_alias", F.lit(ALIAS))
            .withColumn("scored_at", F.lit(datetime.now(timezone.utc)))
            .select("member_id", "index_date", "target", "model_name", "model_version", "score",
                    "score_pctile", "scored_at", "model_alias"))
# ASSUMPTION: replaceWhere on index_date AND target, so scoring one target doesn't wipe the others'
# rows for that date. Shadow table rows carry model_version, so champion vs challenger runs can be compared.
(scored.write.mode("overwrite").option("mergeSchema", "true")
       .option("replaceWhere", f"index_date = '{INDEX_DATE}' AND target = '{target}' AND model_alias = '{ALIAS}'")
       .saveAsTable(SCORES))
print(f"scored {scored.count()} members ({INDEX_DATE}) with {name} v{version} -> {SCORES}")

# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Batch scoring with the champion models
# MAGIC Builds the feature snapshot for `scoring_date` if missing, scores every member with each target's
# MAGIC `@champion` model through `fe.score_batch` (features looked up from `gold.member_features`), and writes
# MAGIC `gold.member_risk_scores` (one row per member × model × scoring date, replaced on re-run).
# MAGIC The `gold.v_care_mgmt_worklist` view (see `../sql/gold_views.sql`) ranks members for outreach and feeds the UI.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
dbutils.widgets.text("scoring_date", "2026-07-01", "Scoring (index) date")
dbutils.widgets.text("models", "ip90,ed90,cost90", "Targets to score")

from functools import reduce
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow import MlflowClient
import mlflow
from pyspark.sql import DataFrame, Window, functions as F
from hcmp.features import build_member_features, reference_tables

mlflow.set_registry_uri("databricks-uc")
fe, client = FeatureEngineeringClient(), MlflowClient()
SCORING_DATE = dbutils.widgets.get("scoring_date")
FEATURE_TABLE = fq(CATALOG, "gold", "member_features")
SCORE_TABLE = fq(CATALOG, "gold", "member_risk_scores")
REGISTRY = {"ip90": "ip_admit_90d_risk", "ed90": "ed_visit_90d_risk", "cost90": "cost_90d"}
# `target` values written to the score table (shared with ../../mlops/databricks/batch_score_spark.py)
TARGET_NAME = {"ip90": "ip_admit_90d", "ed90": "ed_visit_90d", "cost90": "cost_90d"}

# COMMAND ----------
# Make sure the snapshot exists (scoring dates after the last feature build).
have = spark.table(FEATURE_TABLE).filter(F.col("index_date") == F.lit(SCORING_DATE).cast("date")).limit(1).count()
if not have:
    t = {s: spark.table(fq(CATALOG, "silver", s)) for s in SOURCES}
    ref = {n: spark.table(fq(CATALOG, "ref", n)) for n in reference_tables(spark)}
    fe.write_table(name=FEATURE_TABLE, df=build_member_features(t, SCORING_DATE, ref), mode="merge")

cohort = spark.table(FEATURE_TABLE).filter(F.col("index_date") == F.lit(SCORING_DATE).cast("date")) \
              .select("member_id", "index_date")

# COMMAND ----------
outs = []
KEYS = [k.strip() for k in dbutils.widgets.get("models").split(",") if k.strip()]
for key in KEYS:
    name = fq(CATALOG, "care_mgmt", REGISTRY[key])
    mv = client.get_model_version_by_alias(name, "champion")
    scored = fe.score_batch(model_uri=f"models:/{name}@champion", df=cohort, result_type="double")
    outs.append(scored.select(
        "member_id", "index_date", F.lit(TARGET_NAME[key]).alias("target"), F.lit(name).alias("model_name"),
        F.lit(int(mv.version)).alias("model_version"), F.col("prediction").alias("score"),
        F.percent_rank().over(Window.orderBy("prediction")).alias("score_pctile"),
        F.current_timestamp().alias("scored_at")))
    print(f"{key}: scored with {name} v{mv.version}")

# ASSUMPTION: classifiers logged with fe.log_model + mlflow.lightgbm return P(class=1) as `prediction`
# via the pyfunc flavour; if a model returns class labels instead, log it with a pyfunc wrapper (see ../../mlops/pyfunc_model.py).
scores = reduce(DataFrame.unionByName, outs)
if spark.catalog.tableExists(SCORE_TABLE):
    # Replace only the targets scored in this run, so scoring one model keeps the others' rows for the date.
    targets_sql = ", ".join(f"'{TARGET_NAME[k]}'" for k in KEYS)
    (scores.write.mode("overwrite")
     .option("replaceWhere", f"index_date = DATE'{SCORING_DATE}' AND target IN ({targets_sql})")
     .saveAsTable(SCORE_TABLE))
else:
    scores.write.partitionBy("index_date").saveAsTable(SCORE_TABLE)
display(spark.table(SCORE_TABLE).filter(F.col("index_date") == F.lit(SCORING_DATE).cast("date"))
        .groupBy("target", "model_version").agg(F.count("*").alias("members"), F.avg("score").alias("mean_score")))

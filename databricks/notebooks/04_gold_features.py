# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Gold: member features (Feature Store) and labels
# MAGIC Builds one feature row per member enrolled on each index date with `hcmp.features` (PySpark port of `build_features.py`,
# MAGIC parity-checked locally: 101/101 columns match) and writes:
# MAGIC
# MAGIC | Table | Key | Notes |
# MAGIC |---|---|---|
# MAGIC | `gold.member_features` | `member_id`, `index_date` (time-series key) | Unity Catalog feature table, point-in-time lookups |
# MAGIC | `gold.member_labels` | `member_id`, `index_date` | 90-day outcomes; only for index dates whose 90-day window is complete |
# MAGIC
# MAGIC `index_dates` takes a comma list (`2026-07-01`) or a monthly range (`monthly:2025-07-01:2026-07-01`).
# MAGIC **ASSUMPTION:** monthly snapshots 2025-07-01 → 2026-07-01, matching the cohort design in `../../models/config.py`.
# MAGIC Dates already in the table are replaced, so re-runs are idempotent.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
dbutils.widgets.text("index_dates", "monthly:2025-07-01:2026-07-01", "Index dates")
dbutils.widgets.text("data_end_date", "2026-09-30", "Last date with complete claims")

import pandas as pd
from pyspark.sql import functions as F
from hcmp.features import FEATURE_COLUMNS, build_labels, build_member_features, reference_tables

spec = dbutils.widgets.get("index_dates").strip()
if spec.startswith("monthly:"):
    _, start, end = spec.split(":")
    INDEX_DATES = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="MS")]
else:
    INDEX_DATES = [d.strip() for d in spec.split(",") if d.strip()]
DATA_END = pd.Timestamp(dbutils.widgets.get("data_end_date"))
print(INDEX_DATES)

# COMMAND ----------
t = {s: spark.table(fq(CATALOG, "silver", s)) for s in SOURCES}
# Code sets from the governed ref tables (written by 03_reference_tables), not from the Python module.
ref = {name: spark.table(fq(CATALOG, "ref", name)) for name in reference_tables(spark)}

from functools import reduce
from pyspark.sql import DataFrame
feats = reduce(DataFrame.unionByName, [build_member_features(t, d, ref) for d in INDEX_DATES])
label_dates = [d for d in INDEX_DATES if pd.Timestamp(d) + pd.Timedelta(days=90) <= DATA_END + pd.Timedelta(days=1)]
labels = reduce(DataFrame.unionByName, [build_labels(t, d) for d in label_dates]) if label_dates else None

# COMMAND ----------
# MAGIC %md ### Feature table (Unity Catalog Feature Engineering)

# COMMAND ----------
from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()
FEATURE_TABLE = fq(CATALOG, "gold", "member_features")

if not spark.catalog.tableExists(FEATURE_TABLE):
    fe.create_table(
        name=FEATURE_TABLE,
        primary_keys=["member_id", "index_date"],
        timeseries_columns="index_date",
        schema=feats.schema,
        description="Member-level care-management features (utilisation, cost, Charlson, CMS-HCC, NYU ED, labs, "
                    "vitals, LACE, HOSPITAL) as of index_date. Built by hcmp.features from silver claims/EHR tables.",
    )
fe.write_table(name=FEATURE_TABLE, df=feats, mode="merge")
spark.sql(f"ALTER TABLE {FEATURE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")  # online store / monitoring
spark.sql(f"COMMENT ON COLUMN {FEATURE_TABLE}.gender IS 'Sensitive attribute: used for fairness slices'")
spark.sql(f"COMMENT ON COLUMN {FEATURE_TABLE}.ethnicity IS 'Sensitive attribute: used for fairness slices'")

# COMMAND ----------
# MAGIC %md ### Labels (separate table: never joined into the feature table, so scoring cannot leak them)

# COMMAND ----------
LABEL_TABLE = fq(CATALOG, "gold", "member_labels")
if labels is not None:
    if spark.catalog.tableExists(LABEL_TABLE):
        dates_sql = ", ".join(f"DATE'{d}'" for d in label_dates)
        labels.write.mode("overwrite").option("replaceWhere", f"index_date IN ({dates_sql})").saveAsTable(LABEL_TABLE)
    else:
        labels.write.saveAsTable(LABEL_TABLE)

# COMMAND ----------
# Sanity checks that fail the job instead of silently training on a broken table.
f = spark.table(FEATURE_TABLE).filter(F.col("index_date").isin(INDEX_DATES))
from hcmp.features import enrolled_members
counts = {r["index_date"].isoformat(): r["count"] for r in f.groupBy("index_date").count().collect()}
expected = {d: enrolled_members(t, d).count() for d in INDEX_DATES}
assert counts == expected, f"rows per index date {counts} != enrolled members {expected}"
assert len(spark.table(FEATURE_TABLE).columns) == len(FEATURE_COLUMNS) + 2
display(spark.table(LABEL_TABLE).groupBy("index_date").agg(
    F.count("*").alias("members"), F.avg("ip_admit_next_90d").alias("ip_rate"),
    F.avg("ed_visit_next_90d").alias("ed_rate"), F.avg("total_paid_next_90d").alias("avg_paid")).orderBy("index_date"))

# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver: type, validate, de-duplicate
# MAGIC For each bronze table:
# MAGIC 1. cast to the schema in `src/hcmp/tables.py` (dates `yyyy-MM-dd`, amounts double);
# MAGIC 2. send rows that fail a rule to `<catalog>.silver.<table>_quarantine` with the reason;
# MAGIC 3. keep the latest-ingested row per natural key (a resent file replaces the earlier version);
# MAGIC 4. overwrite `<catalog>.silver.<table>`.
# MAGIC
# MAGIC **ASSUMPTION:** full refresh every run (the mock data is small). For production volumes switch step 4 to a
# MAGIC `MERGE` on the natural key, driven by bronze's change data feed.
# MAGIC Real 837/835 data would also need claim adjustment/reversal handling here (keep only the final version), and ED
# MAGIC classification by revenue code 045x / POS 23 instead of a ready-made `claim_type`.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
from functools import reduce
from pyspark.sql import Window, functions as F

# Table-specific rules on top of the not-null checks in tables.REQUIRED: (name, condition that must hold)
RULES = {
    "claims_header": [("claim_type_valid", F.col("claim_type").isin("IP", "ED", "OP")),
                      ("dates_ordered", F.col("service_to") >= F.col("service_from")),
                      ("paid_le_allowed", F.coalesce(F.col("paid_amt") <= F.col("allowed_amt") + 0.01, F.lit(True)))],
    "members": [("gender_valid", F.col("gender").isin("M", "F", "U"))],
    "labs": [("value_present", F.col("value").isNotNull())],
    "vitals": [("value_present", F.col("value").isNotNull())],
}

def to_silver(source: str):
    schema, key = SILVER[source]
    bronze = spark.table(fq(CATALOG, "bronze", source))
    typed = bronze.select(
        *[(F.to_date(F.col(f.name), "yyyy-MM-dd") if f.dataType.simpleString() == "date"
           else F.col(f.name).cast(f.dataType)).alias(f.name) for f in schema.fields],
        "_source_file", "_ingest_ts")
    checks = [(f"{c}_not_null", F.col(c).isNotNull()) for c in REQUIRED[source]] + RULES.get(source, [])
    failed = F.filter(F.array(*[F.when(~F.coalesce(cond, F.lit(False)), F.lit(name)) for name, cond in checks]),
                      lambda x: x.isNotNull())
    typed = typed.withColumn("_dq_failures", failed)
    bad = typed.filter(F.size("_dq_failures") > 0)
    good = typed.filter(F.size("_dq_failures") == 0).drop("_dq_failures")

    if key:
        w = Window.partitionBy(*key).orderBy(F.desc("_ingest_ts"), F.desc("_source_file"))
        good = good.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")
    else:
        # labs / vitals: no natural key. `_row_id` = ingest order, used as the tie-breaker for "most recent value"
        # when one member has two results for the same test on the same day.
        good = good.orderBy("_ingest_ts", "_source_file").withColumn("_row_id", F.monotonically_increasing_id())

    good.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq(CATALOG, "silver", source))
    bad.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq(CATALOG, "silver", f"{source}_quarantine"))
    return good.count(), bad.count()

summary = []
for s in SOURCES:
    n_good, n_bad = to_silver(s)
    summary.append((s, n_good, n_bad))
    print(f"silver.{s}: {n_good:,} rows, quarantined {n_bad:,}")

# COMMAND ----------
# Fail the job if more than 1% of any table is quarantined (threshold is an ASSUMPTION; tune with the data owners).
for s, g, b in summary:
    assert b <= 0.01 * max(g + b, 1), f"{s}: {b} of {g + b} rows failed data-quality rules"

# Liquid clustering on the join keys used by the feature build.
for s, cols in [("claims_header", "member_id, service_from"), ("claims_dx", "claim_id"),
                ("labs", "member_id, lab_name"), ("vitals", "member_id, vital_name")]:
    spark.sql(f"ALTER TABLE {fq(CATALOG, 'silver', s)} CLUSTER BY ({cols})")
    spark.sql(f"OPTIMIZE {fq(CATALOG, 'silver', s)}")

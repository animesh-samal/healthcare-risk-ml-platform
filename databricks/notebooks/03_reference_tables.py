# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Reference code sets → `<catalog>.ref`
# MAGIC Persists the Charlson, CMS-HCC, NYU ED, lab-rule and discharge-status code sets from
# MAGIC `src/hcmp/reference_data.py` so SQL users and the feature build read the same values.
# MAGIC In production these come from licensed sources (Quan 2005, CMS-HCC model software, NYU Wagner) and are
# MAGIC versioned yearly; the mock subset is representative only.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
from hcmp.features import reference_tables

for name, df in reference_tables(spark).items():
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq(CATALOG, "ref", name))
    print(f"ref.{name}: {df.count()} rows")

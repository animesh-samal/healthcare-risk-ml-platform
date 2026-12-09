# Databricks notebook source
# MAGIC %md
# MAGIC Shared setup, pulled into every pipeline notebook with `%run ./_bootstrap`.
# MAGIC Puts `../src` on the path (bundle-deployed workspace files) and reads the common widgets.

# COMMAND ----------
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

dbutils.widgets.text("catalog", "healthcare_ml", "Unity Catalog catalog")
CATALOG = dbutils.widgets.get("catalog")
spark.sql(f"USE CATALOG {CATALOG}")

from hcmp.tables import SOURCES, SILVER, REQUIRED, fq, volume_path  # noqa: E402,F401
print(f"catalog={CATALOG}")

# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Unity Catalog setup
# MAGIC Creates the catalog, the medallion schemas and the landing volume. Idempotent.
# MAGIC
# MAGIC | Schema | Holds |
# MAGIC |---|---|
# MAGIC | `landing` | volume `raw_files`: CSV drops, one folder per source (`/Volumes/<catalog>/landing/raw_files/claims_header/…`) |
# MAGIC | `bronze` | raw rows as strings + lineage (`_source_file`, `_ingest_ts`) |
# MAGIC | `silver` | typed, validated, de-duplicated tables + `<table>_quarantine` |
# MAGIC | `ref` | code sets (Charlson, HCC, NYU ED, lab rules) |
# MAGIC | `gold` | `member_features` (Feature Store), `member_labels`, `member_risk_scores` |
# MAGIC | `care_mgmt` | registered MLflow models (same location as `../../mlops/config.py`) |
# MAGIC
# MAGIC **ASSUMPTION:** the person running this can create catalogs. On a shared metastore an admin usually
# MAGIC creates the catalog once (with a managed location) and this notebook only creates schemas.

# COMMAND ----------
dbutils.widgets.text("catalog", "healthcare_ml", "Unity Catalog catalog")
dbutils.widgets.text("phi_readers_group", "care_mgmt_analysts", "Group allowed to read silver/gold")
CATALOG = dbutils.widgets.get("catalog")
READERS = dbutils.widgets.get("phi_readers_group")

# COMMAND ----------
spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG} COMMENT 'Care-management risk platform (synthetic payer data)'")
for schema, comment in [("landing", "Raw file drops"), ("bronze", "Raw source rows"),
                        ("silver", "Typed and validated source tables"), ("ref", "Clinical code sets"),
                        ("gold", "Member features, labels and scores"), ("care_mgmt", "Registered models")]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema} COMMENT '{comment}'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.landing.raw_files COMMENT 'CSV extracts from source systems'")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Grants (least privilege; these also feed the identity-access graph later)
# MAGIC Engineers own bronze/silver; analysts read gold only. Uncomment once the groups exist.

# COMMAND ----------
grants = [
    f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{READERS}`",
    f"GRANT USE SCHEMA, SELECT ON SCHEMA {CATALOG}.gold TO `{READERS}`",
    f"GRANT USE SCHEMA, EXECUTE ON SCHEMA {CATALOG}.care_mgmt TO `{READERS}`",
]
for g in grants:
    print(g)
    # spark.sql(g)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Load the mock CSVs into the landing volume (dev only)
# MAGIC In a real deployment the source systems write here. For the mock data, upload
# MAGIC `healthcare_mock_data/data/raw/*.csv` with the Databricks CLI:
# MAGIC ```
# MAGIC for t in members enrollment claims_header claims_dx labs vitals; do
# MAGIC   databricks fs cp data/raw/$t.csv dbfs:/Volumes/healthcare_ml/landing/raw_files/$t/$t.csv --overwrite
# MAGIC done
# MAGIC ```

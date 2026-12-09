# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze ingest (Auto Loader)
# MAGIC Incrementally loads every new CSV in `/Volumes/<catalog>/landing/raw_files/<source>/` into
# MAGIC `<catalog>.bronze.<source>`. All columns stay strings (typing happens in silver), unexpected columns land in
# MAGIC `_rescued_data`, and each row carries `_source_file`, `_file_mtime` and `_ingest_ts`.
# MAGIC Runs as a batch (`availableNow`), so the job finishes when the backlog is loaded.

# COMMAND ----------
# MAGIC %run ./_bootstrap

# COMMAND ----------
from pyspark.sql import functions as F

checkpoint_root = f"/Volumes/{CATALOG}/landing/raw_files/_checkpoints/bronze"

def ingest(source: str):
    cols = SILVER[source][0].fieldNames()
    stream = (spark.readStream.format("cloudFiles")
              .option("cloudFiles.format", "csv")
              .option("header", "true")
              .option("cloudFiles.schemaLocation", f"{checkpoint_root}/{source}/_schema")
              .option("cloudFiles.inferColumnTypes", "false")          # strings only in bronze
              .option("cloudFiles.schemaEvolutionMode", "rescue")
              .schema(", ".join(f"{c} string" for c in cols))
              .load(volume_path(CATALOG, source))
              .select("*",
                      F.col("_metadata.file_path").alias("_source_file"),
                      F.col("_metadata.file_modification_time").alias("_file_mtime"),
                      F.current_timestamp().alias("_ingest_ts")))
    q = (stream.writeStream.format("delta")
         .option("checkpointLocation", f"{checkpoint_root}/{source}")
         .option("mergeSchema", "true")
         .trigger(availableNow=True)
         .toTable(fq(CATALOG, "bronze", source)))
    q.awaitTermination()
    return spark.table(fq(CATALOG, "bronze", source)).count()

for s in SOURCES:
    print(f"bronze.{s}: {ingest(s):,} rows")

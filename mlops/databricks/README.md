# Running the MLOps layer on Databricks

Status: **written, not yet run in a workspace** (the build environment has no Databricks access). The local
path (`MLOPS_TARGET=local`) is tested end to end.

| Local (tested) | Databricks |
|---|---|
| SQLite tracking + registry in `mlops/store/` | Workspace tracking (`databricks`) + Unity Catalog registry (`databricks-uc`) |
| model `ip_admit_90d_risk` | `healthcare_ml.care_mgmt.ip_admit_90d_risk` (override with `MLOPS_UC_CATALOG` / `MLOPS_UC_SCHEMA`) |
| aliases `champion` / `challenger` / `previous_champion` | same aliases (UC supports aliases natively; stages are not used) |
| `python -m mlops.batch_score` | **Databricks thread's `hcmp_batch_scoring` job** (`fe.score_batch` on `<catalog>.gold.member_features`, writes `<catalog>.gold.member_risk_scores`). `databricks/batch_score_spark.py` writes the same schema (+ model_alias) to `gold.member_risk_scores_shadow` for ad-hoc or challenger runs; it refuses the production table |
| `bash mlops/serve.sh` (`mlflow models serve`) | `databricks/serving_endpoint.py` (Model Serving, optional challenger traffic split, inference tables on) |
| `python -m mlops.monitor` (PSI + fairness) | same module, or Lakehouse Monitoring on `member_risk_scores` (InferenceLog profile, `slicing_exprs=["gender","ethnicity"]`) |
| cron + `python -m mlops.retrain` | `databricks/mlops_job.yml` (weekly monitor -> retrain -> redeploy; scoring stays in the Databricks thread's job) |

Switch everything with one variable:

```bash
export MLOPS_TARGET=databricks            # uses DATABRICKS_HOST / DATABRICKS_TOKEN or ~/.databrickscfg
python -m mlops.train --task ip90         # logs to /Shared/healthcare_ml/care_mgmt_ip90, registers in UC
```

Agreed with the Databricks thread (2026-12-03): catalogs `healthcare_ml` (prod) / `healthcare_ml_dev` (dev); models in
`<catalog>.care_mgmt`; features `<catalog>.gold.member_features` (UC feature table, keys member_id + index_date,
13 monthly snapshots, enrolled members only); labels `gold.member_labels`; scores `gold.member_risk_scores`
(member_id, index_date, target, model_name, model_version, score, score_pctile, scored_at; replaceWhere on index_date).
Training on Databricks logs with `fe.log_model` (feature lookups). The models' champion/challenger aliases,
serving endpoint and monitoring are this layer's job.

Open items:
1. `mlops.data.load_features` reads the CSV/parquet. On Databricks, point `FEATURES_PATH`/`LABELS_PATH` at an
   exported parquet, or swap in `spark.table(...).toPandas()` (5k rows is fine) once the gold tables exist.
2. UC grants: the job principal needs `USE CATALOG`, `USE SCHEMA`, `CREATE MODEL` on `healthcare_ml.care_mgmt`,
   and `EXECUTE` on the model for serving.
3. Feature Store: if the feature table is published to UC Feature Engineering, log with
   `fe.log_model(..., training_set=...)` so serving looks features up by `member_id`. Not done in v1.

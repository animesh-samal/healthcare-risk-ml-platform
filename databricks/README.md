# Databricks port: Delta medallion, Feature Store, MLflow, Workflows

The pandas pipeline (`../build_features.py`) ported to Databricks as an Asset Bundle.
Nothing here has run on a real workspace yet: the PySpark feature logic is validated locally (see Parity), the
notebooks and bundle are written against current Databricks APIs but untested end to end.

```
databricks.yml              bundle: variables (catalog, runtime, node type, warehouse), dev/prod targets
resources/jobs.yml          two Workflows jobs: hcmp_training_pipeline (monthly) and hcmp_batch_scoring (weekly)
src/hcmp/tables.py          Unity Catalog names + silver schemas, natural keys, required columns
src/hcmp/reference_data.py  code sets (copy of ../reference.py with lab rules as thresholds)
src/hcmp/features.py        PySpark feature + label builder, any index date, multi-snapshot
notebooks/00..06            setup → bronze → silver → ref → gold features → train → batch score
sql/gold_views.sql          care-manager worklist + leadership summary views, SQL cross-check of one feature
tests/test_parity.py        local check: Spark output vs data/features/*.csv
```

## Data flow

| Layer | Objects (`<catalog>` = `healthcare_ml`, `healthcare_ml_dev` in dev) | Built by |
|---|---|---|
| landing | volume `landing.raw_files/<source>/*.csv` | source systems (or `databricks fs cp` for the mock CSVs) |
| bronze | `bronze.{members, enrollment, claims_header, claims_dx, labs, vitals}`: strings + `_source_file`, `_file_mtime`, `_ingest_ts`, `_rescued_data` | 01, Auto Loader `availableNow` |
| silver | same six tables, typed; latest row per natural key; `<table>_quarantine` with `_dq_failures`; liquid clustering | 02 |
| ref | `charlson_map`, `charlson_hierarchy`, `hcc_map`, `hcc_hierarchy`, `nyu_ed`, `lab_rules`, `discharge_status` | 03 |
| gold | `member_features` (UC feature table, PK `member_id` + time-series key `index_date`, 101 features), `member_labels`, `member_risk_scores`, views `v_care_mgmt_worklist`, `v_risk_summary` | 04, 06, SQL task |
| models | `care_mgmt.{ip_admit_90d_risk, ed_visit_90d_risk, cost_90d}` with aliases `champion` / `challenger` / `previous_champion` | 05 |

Production scores come only from this bundle's `06_batch_score` (`target` = `ip_admit_90d` / `ed_visit_90d` / `cost_90d`, replaced per index_date + target). `../mlops/databricks/batch_score_spark.py` writes challenger shadow runs to `gold.member_risk_scores_shadow`, and `../mlops/databricks/mlops_job.yml` handles monitoring, retrain trigger and serving.

Registry names, aliases, catalog and the `/Shared/healthcare_ml` experiment folder match `../mlops/config.py`;
the monthly snapshot design (train ≤ 2026-04-01, out-of-time test 2026-07-01) matches `../models/config.py`.

## Jobs

**hcmp_training_pipeline** (1st of month 03:00 ET, paused): `setup_uc → bronze_ingest → silver → gold_features`
(with `reference_tables` in parallel) `→ train_ip90 | train_ed90 | train_cost90 → batch_score → gold_views` (SQL warehouse).
Training uses `FeatureLookup(..., timestamp_lookup_key="index_date")` so each label row gets the features as of its own
date, logs with `fe.log_model` (feature lineage), and promotes the challenger only if it beats the champion
(AUPRC for the classifiers, −RMSE for cost).

**hcmp_batch_scoring** (Mondays 05:00 ET, paused): ingest → silver → build the scoring-date snapshot if missing →
`fe.score_batch` with each `@champion` → `gold.member_risk_scores` → views.

```bash
cd healthcare_mock_data/databricks
databricks bundle validate -t dev
databricks bundle deploy -t dev
for t in members enrollment claims_header claims_dx labs vitals; do
  databricks fs cp ../data/raw/$t.csv dbfs:/Volumes/healthcare_ml_dev/landing/raw_files/$t/$t.csv --overwrite
done
databricks bundle run -t dev hcmp_training_pipeline
```

## Parity

`tests/test_parity.py` reads the raw CSVs into the silver schemas with local Spark (tested with PySpark 4.0.1 / Java 21),
builds index date 2026-07-01 and compares to `data/features/member_features.csv` and `labels.csv`:

- **member_features: 101/101 columns match on all 5,000 members; labels 3/3.**
- 92 cells differ only where a member has two results for the same lab/vital on its most recent day (127 lab and
  1,608 vital same-day duplicates in the raw data). pandas picks one arbitrarily (unstable sort); Spark takes the last
  ingested row (`_row_id`). The test lists these members and does not count them as failures.
- It also checks that `src/hcmp/reference_data.py` still matches `../reference.py`, including the lab rules.
- All 13 monthly snapshots (2025-07-01 → 2026-07-01) build; see the cohort assumption for row counts.

```bash
python -m venv .venv && .venv/bin/pip install "pyspark>=3.5" pandas pyarrow numpy
.venv/bin/python databricks/tests/test_parity.py     # from healthcare_mock_data/
```

## Assumptions (to confirm)

1. **Catalog** `healthcare_ml` (prod) / `healthcare_ml_dev` (dev), models in `care_mgmt`, as in `../mlops/config.py`.
   Notebook 00 creates the catalog; on a shared metastore an admin usually does that.
2. **Runtime** DBR 16.4 LTS ML on a single-user job cluster (`i3.xlarge`, AWS). Change `node_type_id` for Azure/GCP.
   The code also runs on Spark 4 (DBR 17), which is what the local test used.
3. **Cohort** (decided 2026-12-03): each snapshot holds only members with an enrollment span covering its index date
   (`hcmp.features.enrolled_members`). On 2026-07-01 that is all 5,000, so parity with pandas is unaffected; earlier
   snapshots are smaller. Pass `members=` to override.
4. **Enrollment risk score**: the latest span with `eff_date <= index_date` (pandas assumes one span per member).
5. **Silver is a full refresh** each run; switch to `MERGE` on the natural key for real volumes. Real 837/835 data
   needs adjustment/reversal handling and revenue-code ED classification here.
6. **Data-quality gate**: the job fails if more than 1% of a table is quarantined.
7. **Same-day lab/vital ties**: last ingested row wins.
8. **Training notebook is a baseline** (LightGBM, fixed params). The models thread's trainers can replace task
   `train_*` as long as they register under the same names and log with `fe.log_model`.
9. **Batch scoring** assumes the logged LightGBM classifiers return P(class = 1) from `fe.score_batch`; if they return
   labels, log a pyfunc wrapper (`../mlops/pyfunc_model.py`).
10. **SQL warehouse** is looked up by the name "Serverless Starter Warehouse"; change `warehouse_id` in `databricks.yml`.

## Not done yet

Lakehouse Monitoring (drift, fairness by gender/ethnicity) on `member_risk_scores`, Model Serving endpoint +
online feature store, GraphFrames member–provider graph tables, and the UC audit-log tables for the access graph.

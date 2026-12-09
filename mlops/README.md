# MLOps layer (MLflow): tracking, registry, serving, monitoring, retraining

Everything needed to take a risk model from training to a served, monitored, retrainable champion.
Tested end to end locally (MLflow 3.18, Python 3.13): `bash mlops/run_all.sh` runs the whole loop in about 2 minutes.
The Databricks path is written but has not been run in a workspace yet (see `databricks/README.md`).

```
            train.py ──► MLflow run (metrics, fairness, calibration, SHAP importance, reference profile)
   trainer plug-in          │
 (placeholder LightGBM,     ▼
  models-thread adapter,  registry: version N, alias "challenger"  ──registry.py promote (gated)──► "champion"
  any module:function)                                              ◄──registry.py rollback──  "previous_champion"
                                          │
              ┌───────────────────────────┼──────────────────────────────┐
              ▼                           ▼                              ▼
     batch_score.py              serve.sh (mlflow models serve)   databricks/serving_endpoint.py
  outputs/scores/*.parquet       POST /invocations                 Model Serving + inference tables
              │
              ▼
        monitor.py  (PSI drift, fairness by gender/ethnicity, performance when labels arrive)
              │
              ▼
        retrain.py  (rules R1-R6 ──► train challenger ──► gated promote)
```

## Quick start

```bash
cd <repo root>
python3 -m venv .venv && .venv/bin/pip install -r mlops/requirements.txt   # + xgboost joblib for the models-thread champions
PYTHON=.venv/bin/python bash mlops/run_all.sh
.venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlops/store/mlflow.db       # browse runs + registry
```

> `mlops/store/` was created in the cloud build environment, and its artifact paths are absolute. On your own
> machine, delete `mlops/store/` and `mlops/outputs/` and rerun `run_all.sh` to get a store with local paths.

## Files

| File | Purpose |
|---|---|
| `config.py` | Tracking/registry target (`MLOPS_TARGET=local|databricks`), task definitions, model names, aliases, feature source |
| `data.py` | Feature loading, the shared deterministic split (`md5(member_id) % 100`: <60 train, <80 valid, else test), preprocessing |
| `trainers.py` | **Training plug-in contract** + placeholder LightGBM |
| `adapters/models_thread.py` | Registers the models thread's saved champions (`models/output/artifacts/`) without retraining |
| `examples/logreg_trainer.py` | Example non-tree plug-in (exercises model-agnostic SHAP) |
| `pyfunc_model.py` | `RiskModel` pyfunc: features in, `risk_score`, `risk_tier`, top-N SHAP drivers out |
| `train.py` | Train, evaluate, log, register as `challenger` (bootstraps `champion` if none) |
| `registry.py` | `status`, `promote` (gated), `rollback` |
| `batch_score.py` | Score a feature snapshot with an alias and write `outputs/scores/` |
| `serve.sh`, `rest_client.py` | Local REST serving and a test client |
| `metrics.py` | Performance, fairness and PSI functions |
| `monitor.py` | Drift + fairness + performance report (`outputs/monitoring/<task>_<ts>/report.md`) |
| `retrain.py` | Retraining trigger |
| `simulate_drift.py` | Demo only: a shifted copy of the snapshot so drift has something to catch |
| `databricks/` | UC registry, spark_udf batch job, Model Serving endpoint, Asset Bundle jobs (untested) |

## Tasks and registered models

| Task | Label (`data/features/labels.csv` unless noted) | Registered model (local / UC) | Promotion metric |
|---|---|---|---|
| `ip90` | `ip_admit_next_90d` | `ip_admit_90d_risk` / `healthcare_ml.care_mgmt.ip_admit_90d_risk` | AUPRC |
| `ed90` | `ed_visit_next_90d` | `ed_visit_90d_risk` | AUPRC |
| `cost90` | `total_paid_next_90d` | `cost_90d` | −RMSE |
| `readmit30` | `readmit_30d` in `models/output/cohorts/readmission.parquet` (one row per discharge) | `readmit_30d_risk` | AUPRC |
| `cost12` | `cost_12mo` in `models/output/cohorts/cost.parquet` | `cost_12mo` | −RMSE |

Cohort tasks use the models thread's out-of-time test rows as the holdout and hash-split their train rows into train/valid. Outcome monitoring for them is not wired in v1.

## Plugging in training code

A trainer is any function `train(X_train, y_train, X_valid, y_valid, task) -> estimator | (estimator, params)`.
The estimator needs to be picklable and expose `predict_proba` (classification) or `predict` (regression). Tree models get exact TreeSHAP drivers.
Other models get a permutation explainer, or a model can supply its own with `shap_explainer_factory`. The full contract is in `trainers.py`.

```bash
python -m mlops.train --task ip90 --trainer models.my_module:train --extra-pip xgboost
python -m mlops.registry promote --task ip90
```

## Model output contract (batch, REST, UI, RAG copilot)

`member_id, risk_score, risk_tier (high = top 5% of validation scores, medium = top 20%),
driver_{1..3}_feature, driver_{1..3}_value, driver_{1..3}_impact, drivers_json`

Drivers are the features pushing risk **up** the most for that member. Impact is a SHAP value, in log-odds for
classifiers and in prediction (or log) units for cost. Request params: `top_n` (default 3) and `explain` (default true; false is faster).

REST request (local `mlflow models serve` or Databricks Model Serving):

```json
{"dataframe_split": {"columns": ["member_id", "age", "gender", "..."], "data": [["M0000001", 71, "F", "..."]]},
 "params": {"top_n": 3}}
```

Every input column is optional; a missing one is treated as missing. Integer columns are `long` and float columns `double`.
Send floats such as `0.0` for double columns, because MLflow will not cast int to double.

## Promotion, monitoring and retraining rules (all assumptions to tune)

- **Promote** when the challenger's metric is strictly greater than the champion's, with both re-scored on the same current holdout, and the challenger passes fairness. A tie keeps the champion. `--force` overrides, and every decision is logged as an MLflow run (`mlops.kind=promotion`).
- **Fairness gate** (at the top-5% outreach threshold, only for groups with n ≥ 100 and ≥ 10 positives): the equal-opportunity (TPR) gap must be ≤ 0.15 and the AUROC gap ≤ 0.08. Selection-rate ratio and calibration ratio are reported but not gated.
- **Drift:** PSI per feature (stable < 0.10 ≤ moderate < 0.25 ≤ major), ranked by SHAP importance, plus PSI on the scores.
- **Retrain triggers:** prediction PSI ≥ 0.20, PSI ≥ 0.25 on any of the 10 most important features, ≥ 10% of features in major drift, the primary metric below 90% of the champion's, failed fairness, or a champion older than 90 days.

## Mock-data v2

`HC_DATA_VERSION=v2` (the same variable the models thread uses) switches everything to the v2 data, which has a realistic readmission effect.
It reads `models/output_v2/` (cohorts and artifacts) and keeps its own registry `mlops/store_v2/` and outputs `mlops/outputs_v2/`, so v1 and v2 never mix.
v2 has no `labels.csv`, so `ip90` and `ed90` are trained and evaluated on the models thread's `snapshot.parquet` cohort (out-of-time test = 2026-07-01), and `cost90` is v1-only.
As of 2026-12-04 the v2 store holds the models thread's four v2 champions as v1 of each model. Readmit30 on the test set: AUROC 0.784, AUPRC 0.510.

## Assumptions and known limits (v1)

1. **Feature source.** The default is `models/output/cohorts/scoring.parquet` when it exists. It is the models thread's rebuild of the 2026-07-01 snapshot, with the same 101 columns plus `months_enrolled` and `plan_type`, and with the 8 index-spanning stays capped. Otherwise the default is `data/features/member_features.csv`. Override with `MLOPS_FEATURES_PATH`.
2. **Holdout.** The placeholder trains on 60% of the 2026-07-01 snapshot (in time), while the models-thread champions are trained on earlier monthly snapshots (out of time). Both are compared on the same hash-split test members. This slightly favours the placeholder.
3. **Fairness power.** The test split has about 47 IP positives, so most ethnicity groups fall below the sample-size floor and the gate effectively checks gender only. The data has ethnicity (Hispanic / not / unknown) but no race.
4. **Gender and ethnicity are model inputs.** Whether to drop them, or use them only for monitoring, is a policy decision for the business.
5. **Drift demo is simulated.** There is only one real snapshot, so `simulate_drift.py` fabricates next month's population. With real monthly snapshots, run `monitor.py` on each new batch.
6. **Retraining a registered external champion re-registers the same artifact.** The retrain job should run `models/train.py` before the adapter step. The Databricks workflow is where that step belongs.
7. **The placeholder cost model under-predicts.** Its mean prediction is $790 against $1,162 actual on test, and it fails the regression calibration-by-group check (women 0.59). Leave it as is: the models thread's `cost_12mo` model replaces it.
8. The pyfunc is logged as a cloudpickled Python object. MLflow recommends "models from code" for production, which is a small follow-up.

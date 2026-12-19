# Supervised risk models (v1)

Champion/challenger models for the care-management platform, trained on the synthetic data in `../data/raw/`.

| Target | Question | Cohort (one row per) | Test set |
|---|---|---|---|
| `readmit_30d` | Unplanned readmission 1–30 days after discharge | inpatient discharge (transfers merged), index = discharge + 1 day | out-of-time: discharges from 2026-03-01 |
| `ip_admit_90d` | Any inpatient admission in the next 90 days | member × monthly index date 2025-07 … 2026-04 | out-of-time: 2026-07-01 snapshot |
| `ed_visit_90d` | Any ED visit in the next 90 days | same as above | same as above |
| `cost_12mo` | Total paid in the next 12 months (Tweedie) | member × index date 2025-07/08/09 | 20% of members held out |

Models per target: baselines (LACE, HOSPITAL, L2 logistic regression; for cost: prior cost, HCC score,
Tweedie GLM), LightGBM and XGBoost (the better one on the validation fold is champion, Platt-calibrated
for binary targets, mean-balanced for cost), and an FT-Transformer deep-learning challenger.

## Files

| File | What it does |
|---|---|
| `config.py` | paths, dates, cohort design, targets. All assumptions are marked `ASSUMPTION:` |
| `cohort.py` | `features_at(tables, index_date)` recomputes the 101 features of `../build_features.py` for any index date, plus `months_enrolled` and `plan_type`; builds the cohorts into `output/cohorts/` |
| `metrics.py` | AUROC/AUPRC with bootstrap CIs, Brier, ECE, calibration deciles, precision/recall/lift @ top 5%, cost deviance/MAE/R²/Gini/top-5% capture, subgroup AUROC |
| `ft_transformer.py` | FT-Transformer in plain PyTorch (missing values get their own learned token) |
| `train.py` | trains and evaluates everything, logs to MLflow, writes the outputs below |
| `predict.py` | batch inference from saved champions for any date (`load_champion`, `score_frame` for MLflow pyfunc / Databricks jobs) |

## Run

```bash
cd <repo root>
pip install pandas numpy pyarrow scikit-learn lightgbm xgboost torch mlflow   # mlflow and torch are optional
python models/cohort.py                 # ~1.5 min: cohorts -> models/output/cohorts/
python models/train.py                  # trains all targets; --skip-dl to skip FT-Transformer, --no-mlflow
python models/predict.py --date 2026-07-01 --out /tmp/scores.parquet
```

MLflow: set `MLFLOW_TRACKING_URI` (e.g. `databricks`) and `MLFLOW_EXPERIMENT`; otherwise runs go to a local
SQLite store `output/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///models/output/mlflow.db`).
One run per target × model, tagged `target`, `model`, `role` (baseline / champion / runner_up / challenger).

## Outputs (`output/`)

| File | Contents |
|---|---|
| `scores.parquet` / `.csv` | one row per member as of 2026-07-01: `readmit_30d_prob` (only members discharged in the prior 30 days, with `readmit_index_discharge_date`), `ip_admit_90d_prob`, `ed_visit_90d_prob`, `cost_12mo_pred`, `*_pctile`, `risk_tier` (high = top 5% on any target, rising = top 20%), observed labels where known, `model_name`, `model_version`, `split` |
| `drivers.parquet` | top 10 SHAP drivers per member per target: `member_id, target, rank, feature, feature_value, shap_value, direction`. SHAP is TreeSHAP in log-odds (binary) or log-cost (cost) units |
| `global_importance.parquet` | mean \|SHAP\| per feature per target on the test rows |
| `metrics.json` | every model's valid/test metrics, calibration deciles, subgroup AUROC (gender, ethnicity) |
| `test_predictions.parquet` | every model's prediction on the test rows (long format) |
| `REPORT.md` | readable results tables |
| `artifacts/<target>/` | champion + runner-up models, calibrator, FT-Transformer weights, `model_info.json` |

## Label fixes compared with `data/features/labels.csv`

1. **Rolling cohorts** instead of one index date, so 30-day readmission and 12-month cost exist at all.
2. **Stays capped at the index date.** `build_features.py` let 8 stays that span 2026-07-01 use post-index
   length of stay and discharge labs. `features_at` truncates open stays at the index date, gives them no
   discharge status, and ignores labs on or after the index date. Otherwise it reproduces `member_features.csv` exactly.
3. **`months_enrolled`** (and `plan_type`) added; members not yet enrolled on an index date are left out.

## Assumptions and known limits

- **Readmission is thin.** 1,191 eligible discharges, 5.7% unplanned 30-day readmissions (68 positives, 28 in test),
  so readmission CIs are wide. The generator draws admissions as a time-homogeneous Poisson process, so there is no
  post-discharge spike; real 30-day readmission rates are ~15%.
- Unplanned readmission = next episode with admit type emergency/urgent; elective readmissions are not positives.
  Discharges with status 02 (transfer to another acute hospital) are not index events.
- Cost has no out-of-time test: a 12-month look-back plus 12-month outcome only fits index dates 2025-07..09.
- The same member appears in several monthly snapshots; fit/validation splits are grouped by member.
- The validation fold is used for early stopping, calibration and champion choice together (fine for v1;
  a v2 should use a separate calibration fold or cross-fitting).
- Because the generator is driven by one hidden frailty variable, GBMs only modestly beat linear baselines,
  and the FT-Transformer is not expected to win; the code is there so the comparison is real on real data.
- **Outputs predate one cohort fix.** `cohort.py` used `groupby().last()` to find each member's most recent stay, which
  filled a still-open stay's missing discharge status from an older stay (49 of ~54,000 snapshot rows). It now uses
  `tail(1)`. Retraining the GBMs and baselines before and after the fix in the same environment: 90-day admission
  AUROC 0.7556 → 0.7558 and AUPRC 0.249 → 0.246; readmission, ED and cost metrics are identical. The committed
  `output/` was not regenerated, because a rerun on newer library versions also shifts ED metrics by about 0.001.

## Data v2 (readmission effect)

`../generate_raw_v2.py` writes `../data/raw_v2/` with the v1 generator plus a post-discharge readmission
hazard (LOS, discharge hemoglobin and sodium, discharge status, prior admissions, emergency admission, frailty;
front-loaded timing). v1 data and outputs are untouched. Run everything against v2 with:

```bash
python generate_raw_v2.py
HC_DATA_VERSION=v2 python models/cohort.py && HC_DATA_VERSION=v2 python models/train.py   # -> models/output_v2/
```

v2 has 1,413 eligible discharges, 17% unplanned 30-day readmissions (97 in test). On the test set, the
readmission champion (LightGBM) reaches AUROC 0.78 and AUPRC 0.51, against LACE at 0.77 / 0.42 and HOSPITAL
at 0.77 / 0.46. Full tables are in `output_v2/REPORT.md`. `output_v2/` has the same file contract as `output/`,
and `model_version` = "v2".

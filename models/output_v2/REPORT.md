# Care-management risk models: results (v2, data raw_v2)

Generated 2026-12-04 06:50 by `models/train.py`. Test rows are held out: out-of-time for readmission (discharges from 2026-03-01) and the 90-day targets (2026-07-01 snapshot), member-grouped 20% for 12-month cost.

## readmit_30d  (champion: lightgbm)

Rows: fit 654, valid 153, test 606.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.765 (0.71-0.82) | 0.424 (0.34-0.51) | 0.1149 | 0.0429 | 0.667 | 4.2 |
| hospital | baseline | 0.771 (0.72-0.82) | 0.464 (0.37-0.57) | 0.1056 | 0.0369 | 0.667 | 4.2 |
| logistic_regression | baseline | 0.784 (0.72-0.84) | 0.479 (0.37-0.59) | 0.1094 | 0.0495 | 0.633 | 4.0 |
| lightgbm | champion | 0.784 (0.73-0.84) | 0.510 (0.42-0.64) | 0.1040 | 0.0474 | 0.733 | 4.6 |
| xgboost | runner_up | 0.792 (0.74-0.84) | 0.530 (0.43-0.64) | 0.1025 | 0.0524 | 0.700 | 4.4 |
| lightgbm_calibrated | champion_calibrated | 0.784 (0.73-0.84) | 0.510 (0.42-0.64) | 0.1028 | 0.0477 | 0.733 | 4.6 |
| ft_transformer | challenger | 0.781 (0.73-0.84) | 0.480 (0.38-0.59) | 0.1152 | 0.0519 | 0.600 | 3.7 |

Test prevalence 0.160 (97 positives of 606).

Top drivers (mean |SHAP| on test): lab_albumin_value, op_visits_6mo, vital_oxygen_saturation, unique_primary_dx_12mo, hcc_risk_score, lab_hemoglobin_value, op_paid_12mo, vital_heart_rate, claims_hcc_weight, op_paid_6mo

## ip_admit_90d  (champion: xgboost)

Rows: fit 39,346, valid 9,873, test 5,000.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.703 (0.67-0.74) | 0.133 (0.11-0.18) | 0.0439 | 0.0088 | 0.200 | 4.2 |
| hospital | baseline | 0.613 (0.58-0.65) | 0.110 (0.08-0.15) | 0.0442 | 0.0049 | 0.168 | 3.5 |
| logistic_regression | baseline | 0.715 (0.68-0.75) | 0.183 (0.14-0.24) | 0.0430 | 0.0087 | 0.216 | 4.5 |
| lightgbm | runner_up | 0.706 (0.67-0.74) | 0.198 (0.15-0.25) | 0.0424 | 0.0060 | 0.232 | 4.8 |
| xgboost | champion | 0.714 (0.68-0.75) | 0.203 (0.15-0.26) | 0.0424 | 0.0069 | 0.244 | 5.1 |
| xgboost_calibrated | champion_calibrated | 0.714 (0.68-0.75) | 0.203 (0.15-0.26) | 0.0423 | 0.0040 | 0.244 | 5.1 |
| ft_transformer | challenger | 0.711 (0.67-0.75) | 0.185 (0.14-0.24) | 0.0430 | 0.0069 | 0.248 | 5.2 |

Test prevalence 0.048 (240 positives of 5000).

Top drivers (mean |SHAP| on test): enrollment_hcc_risk_score, op_visits_12mo, unique_providers_6mo, hcc_risk_score, condition_count, age, claims_hcc_count, lab_bun_value, charlson_raw_score, claims_hcc_weight

## ed_visit_90d  (champion: lightgbm)

Rows: fit 39,346, valid 9,873, test 5,000.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.664 (0.64-0.69) | 0.230 (0.21-0.26) | 0.0998 | 0.0161 | 0.368 | 3.1 |
| hospital | baseline | 0.572 (0.55-0.59) | 0.172 (0.15-0.20) | 0.1024 | 0.0116 | 0.252 | 2.1 |
| logistic_regression | baseline | 0.686 (0.66-0.71) | 0.280 (0.25-0.32) | 0.0973 | 0.0069 | 0.400 | 3.4 |
| lightgbm | champion | 0.684 (0.66-0.70) | 0.295 (0.26-0.33) | 0.0964 | 0.0154 | 0.420 | 3.5 |
| xgboost | runner_up | 0.685 (0.66-0.71) | 0.293 (0.26-0.33) | 0.0964 | 0.0166 | 0.432 | 3.6 |
| lightgbm_calibrated | champion_calibrated | 0.684 (0.66-0.70) | 0.295 (0.26-0.33) | 0.0964 | 0.0140 | 0.420 | 3.5 |
| ft_transformer | challenger | 0.689 (0.67-0.71) | 0.278 (0.25-0.31) | 0.0974 | 0.0134 | 0.392 | 3.3 |

Test prevalence 0.119 (595 positives of 5000).

Top drivers (mean |SHAP| on test): hcc_risk_score, op_visits_12mo, enrollment_hcc_risk_score, unique_providers_12mo, claims_hcc_weight, op_paid_12mo, vital_heart_rate, lab_hemoglobin_value, unique_primary_dx_12mo, age

## cost_12mo  (champion: xgboost)

Rows: fit 9,228, valid 2,313, test 2,892.

| model | role | Tweedie deviance | MAE | R² | Gini | top-5% cost capture | mean pred / actual |
|---|---|---|---|---|---|---|---|
| prior_cost | baseline | 196.9 | 5,806 | -0.467 | 0.449 | 0.195 | 4,937 / 4,903 |
| hcc_score | baseline | 1185.5 | 5,220 | 0.184 | 0.568 | 0.281 | 5,093 / 4,903 |
| tweedie_glm | baseline | 109.8 | 5,320 | -1.549 | 0.584 | 0.266 | 5,329 / 4,903 |
| lightgbm | runner_up | 109.7 | 4,505 | 0.333 | 0.567 | 0.273 | 4,068 / 4,903 |
| xgboost | champion | 109.9 | 4,495 | 0.338 | 0.568 | 0.277 | 4,066 / 4,903 |
| xgboost_balanced | champion_calibrated | 108.1 | 4,803 | 0.343 | 0.568 | 0.277 | 4,758 / 4,903 |
| ft_transformer | challenger | 116.0 | 4,812 | 0.251 | 0.533 | 0.239 | 4,475 / 4,903 |

Top drivers (mean |SHAP| on test): condition_count, op_visits_12mo, enrollment_hcc_risk_score, hcc_risk_score, unique_providers_12mo, unique_primary_dx_12mo, vital_oxygen_saturation, age, lab_hemoglobin_value, vital_heart_rate

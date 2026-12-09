# Care-management risk models: results (v1)

Generated 2026-12-03 20:47 by `models/train.py`. Test rows are held out: out-of-time for readmission (discharges from 2026-03-01) and the 90-day targets (2026-07-01 snapshot), member-grouped 20% for 12-month cost.

## readmit_30d  (champion: xgboost)

Rows: fit 532, valid 131, test 528.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.747 (0.65-0.83) | 0.131 (0.08-0.23) | 0.0489 | 0.0233 | 0.154 | 2.9 |
| hospital | baseline | 0.723 (0.61-0.80) | 0.131 (0.07-0.24) | 0.0499 | 0.0190 | 0.154 | 2.9 |
| logistic_regression | baseline | 0.679 (0.60-0.76) | 0.116 (0.06-0.24) | 0.0537 | 0.0423 | 0.192 | 3.6 |
| lightgbm | runner_up | 0.757 (0.67-0.83) | 0.157 (0.09-0.30) | 0.0493 | 0.0287 | 0.154 | 2.9 |
| xgboost | champion | 0.774 (0.69-0.84) | 0.170 (0.09-0.32) | 0.0499 | 0.0279 | 0.154 | 2.9 |
| xgboost_calibrated | champion_calibrated | 0.774 (0.69-0.84) | 0.170 (0.09-0.32) | 0.0494 | 0.0294 | 0.154 | 2.9 |
| ft_transformer | challenger | 0.760 (0.68-0.83) | 0.163 (0.08-0.31) | 0.0500 | 0.0373 | 0.192 | 3.6 |

Test prevalence 0.053 (28 positives of 528).

Top drivers (mean |SHAP| on test): lab_creatinine_value, lab_bun_value, op_paid_6mo, total_paid_6mo, op_visits_6mo, ed_paid_12mo, ip_paid_6mo, plan_type, ip_episode_los_12mo, op_visits_12mo

## ip_admit_90d  (champion: xgboost)

Rows: fit 39,267, valid 9,807, test 5,000.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.742 (0.71-0.78) | 0.174 (0.13-0.22) | 0.0431 | 0.0087 | 0.236 | 4.9 |
| hospital | baseline | 0.636 (0.61-0.67) | 0.130 (0.09-0.17) | 0.0440 | 0.0083 | 0.224 | 4.6 |
| logistic_regression | baseline | 0.744 (0.71-0.78) | 0.238 (0.18-0.30) | 0.0415 | 0.0061 | 0.292 | 6.0 |
| lightgbm | runner_up | 0.753 (0.72-0.79) | 0.242 (0.19-0.30) | 0.0414 | 0.0077 | 0.292 | 6.0 |
| xgboost | champion | 0.756 (0.72-0.80) | 0.249 (0.19-0.31) | 0.0411 | 0.0073 | 0.300 | 6.2 |
| xgboost_calibrated | champion_calibrated | 0.756 (0.72-0.80) | 0.249 (0.19-0.31) | 0.0411 | 0.0073 | 0.300 | 6.2 |
| ft_transformer | challenger | 0.740 (0.70-0.78) | 0.234 (0.18-0.30) | 0.0418 | 0.0100 | 0.296 | 6.1 |

Test prevalence 0.048 (242 positives of 5000).

Top drivers (mean |SHAP| on test): condition_count, hcc_risk_score, claims_hcc_count, enrollment_hcc_risk_score, age, vital_oxygen_saturation, lab_a1c_value, op_paid_6mo, vital_bmi, op_paid_12mo

## ed_visit_90d  (champion: lightgbm)

Rows: fit 39,267, valid 9,807, test 5,000.

| model | role | AUROC (95% CI) | AUPRC (95% CI) | Brier | ECE | precision@5% | lift@5% |
|---|---|---|---|---|---|---|---|
| lace | baseline | 0.665 (0.64-0.69) | 0.230 (0.20-0.26) | 0.1024 | 0.0196 | 0.352 | 2.9 |
| hospital | baseline | 0.577 (0.56-0.60) | 0.183 (0.16-0.21) | 0.1042 | 0.0116 | 0.312 | 2.6 |
| logistic_regression | baseline | 0.675 (0.65-0.70) | 0.278 (0.24-0.31) | 0.1006 | 0.0235 | 0.404 | 3.3 |
| lightgbm | champion | 0.678 (0.65-0.70) | 0.280 (0.24-0.31) | 0.1002 | 0.0143 | 0.392 | 3.2 |
| xgboost | runner_up | 0.678 (0.65-0.70) | 0.282 (0.24-0.31) | 0.1001 | 0.0137 | 0.392 | 3.2 |
| lightgbm_calibrated | champion_calibrated | 0.678 (0.65-0.70) | 0.280 (0.24-0.31) | 0.1002 | 0.0152 | 0.392 | 3.2 |
| ft_transformer | challenger | 0.681 (0.66-0.70) | 0.273 (0.24-0.31) | 0.1014 | 0.0248 | 0.372 | 3.0 |

Test prevalence 0.122 (611 positives of 5000).

Top drivers (mean |SHAP| on test): op_visits_12mo, hcc_risk_score, enrollment_hcc_risk_score, condition_count, claims_hcc_count, unique_providers_12mo, total_allowed_12mo, age, lab_albumin_value, claims_hcc_weight

## cost_12mo  (champion: xgboost)

Rows: fit 9,183, valid 2,291, test 2,861.

| model | role | Tweedie deviance | MAE | R² | Gini | top-5% cost capture | mean pred / actual |
|---|---|---|---|---|---|---|---|
| prior_cost | baseline | 139.3 | 4,890 | 0.059 | 0.433 | 0.200 | 4,286 / 4,491 |
| hcc_score | baseline | 112.1 | 4,464 | 0.186 | 0.570 | 0.254 | 4,209 / 4,491 |
| tweedie_glm | baseline | 105.5 | 4,139 | 0.265 | 0.589 | 0.272 | 4,215 / 4,491 |
| lightgbm | runner_up | 111.2 | 3,899 | 0.265 | 0.569 | 0.267 | 3,609 / 4,491 |
| xgboost | champion | 109.2 | 3,928 | 0.271 | 0.582 | 0.271 | 3,530 / 4,491 |
| xgboost_balanced | champion_calibrated | 105.3 | 4,293 | 0.289 | 0.582 | 0.271 | 4,410 / 4,491 |
| ft_transformer | challenger | 106.8 | 4,312 | 0.241 | 0.581 | 0.255 | 4,477 / 4,491 |

Top drivers (mean |SHAP| on test): op_visits_12mo, hcc_risk_score, enrollment_hcc_risk_score, condition_count, age, claims_hcc_count, charlson_raw_score, unique_primary_dx_12mo, op_paid_6mo, vital_oxygen_saturation

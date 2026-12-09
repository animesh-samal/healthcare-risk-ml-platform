# Care-manager risk dashboard (v1)

A Streamlit app for care managers: a ranked outreach worklist, a member detail page, a cohort summary and a
model-performance view, on the synthetic data in `../data/` and the model outputs in `../models/output/`.

![Worklist](screenshots/1_worklist.png)

## Run

```bash
cd ui
pip install -r requirements.txt          # streamlit, plotly, pandas, numpy, pyarrow
streamlit run app.py                     # http://localhost:8501
```

**Versions.** The sidebar's *Data and model version* picker switches between v1 (`data/raw` + `models/output/`) and any
`models/output_vN/` that has matching `data/raw_vN/` (v2 = mock data with a realistic post-discharge readmission effect).
Each version brings its own members, claims, labs and features (`models/output_vN/cohorts/scoring.parquet`), so member IDs
are not the same people across versions. Default is v1; set `RISKUI_MODEL_VERSION=v2` to change it.

Run it from `ui/` so `.streamlit/config.toml` (light theme) is picked up. `RISKUI_DATA_ROOT=/path/to/healthcare_mock_data`
points it at another copy of the data.

## Pages

| Page | What a care manager does there |
|---|---|
| **Worklist** | Rank members by any score (30-day readmission, 90-day admission, 90-day ED visit, 12-month cost), filter by tier, plan, sex, age, recent discharge, frequent ED use, LACE and condition; see the top two SHAP drivers per member; download the list as CSV. Click a row to open the member. |
| **Member detail** | All scores with tier and percentile, top SHAP drivers per target (red raises risk, blue lowers it), Charlson conditions, LACE / HOSPITAL, last discharge, monthly paid amount by setting, IP and ED encounter list, latest labs with abnormal flags and trends, latest vitals, and the full feature row. |
| **Cohort summary** | Tier mix by plan, predicted-cost concentration, condition prevalence in the top 5% vs everyone else, mean risk by age band / sex / ethnicity, risk vs predicted cost. |
| **Model performance** | On held-out rows: champion AUROC, AUPRC, precision and lift at top 5%, Brier, ROC / PR / calibration curves against the better of LACE and HOSPITAL, every model compared with 95% CIs from `metrics.json`, and a subgroup check by sex, ethnicity and plan. Cost: Gini, top-5% capture, MAE, decile calibration. |

## How scores get in (the one interface)

`riskui/scoring.py::get_bundle()` is the only place pages get scores from. It looks for `models/output/scores.{parquet,csv}`
(then `models/scores.*`) and reloads automatically when those files change. The contract, agreed with the models workstream:

| File | Columns used |
|---|---|
| `scores` | `member_id`, one `<target>_prob` (binary) or `<target>_pred` (cost) per target, observed labels named `<target>` where known, `model_name`, `model_version` |
| `drivers` | `member_id, target, feature, feature_value, shap_value` (top N per member per target) |
| `test_predictions` | `target, model, member_id, y_true, y_pred`: every model on the held-out rows (drives the performance page) |
| `metrics.json` | champion per target, model roles, bootstrap CIs (shown alongside) |

Any new `<name>_prob` / `<name>_pred` column shows up as a new target with no UI change.

**Fallback.** If no model outputs exist, the app fits a transparent placeholder (L2 logistic for 90-day admission and ED
visit, Poisson for 90-day cost, on 16 interpretable features, non-negative coefficients, 5-fold out-of-fold scores)
with exact linear SHAP drivers, and shows a banner saying so. The real v1 models were already in place when this was written,
so the screenshots show real scores.

## Assumptions (please check)

- **Main user is the care manager**, so the worklist is the landing page.
- **Tiers are percentiles of the score you rank by**: Very high = top 1%, High = top 5%, Rising = top 20%. The models'
  own `risk_tier` (top 5% / 20% on any target) is not used yet. A clinical team may want fixed probability cut-offs instead.
- **30-day readmission is scored only for members discharged in the 30 days before 2026-07-01** (80 members), so
  ranking by it shows a short post-discharge list with all tiers selected by default.
- The member page shows claims, labs and vitals **before the index date only**; nothing from the outcome window.
  Encounters that started before the index date are listed with their real end date, which can fall after it.
- SHAP contributions are on the model's link scale (log-odds or log-cost), so they rank drivers but are not percentage points.
- No authentication, no PHI and no write-back (outreach status, notes) yet: this is a read-only demo on synthetic data.

## Next steps worth considering

Outreach status and notes per member (needs a small store), the RAG copilot's outreach brief on the member page,
segment / graph features (care fragmentation) once those threads land, and Databricks Apps or a container deploy.

## Files

```
app.py                 navigation (st.navigation)
views/                 worklist.py, member.py, cohorts.py, performance.py
riskui/data.py         loads features, labels and raw tables (pre-index only)
riskui/scoring.py      score bundle: real model outputs or placeholder; driver labels
riskui/panel.py        member panel (features + scores + percentiles + tiers), shared helpers
riskui/metrics.py      AUROC, AUPRC, calibration, top-k, Gini in plain numpy
riskui/theme.py        chart palette and Plotly template
screenshots/           1440px screenshots of each page
```

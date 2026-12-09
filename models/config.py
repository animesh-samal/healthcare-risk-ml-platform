"""Shared settings for the supervised models (paths, dates, targets, cohort design).

ASSUMPTIONS are marked "ASSUMPTION:" so they are easy to find and revisit.
"""
import os
from pathlib import Path

import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent
DATA_ROOT = MODELS_DIR.parent                      # healthcare_mock_data/
# Data version: v1 = data/raw (original generator), v2 = data/raw_v2 (generate_raw_v2.py, adds a
# post-discharge readmission effect). Select with HC_DATA_VERSION=v2; outputs go to output/ or output_v2/.
DATA_VERSION = os.environ.get("HC_DATA_VERSION", "v1")
RAW_DIR = DATA_ROOT / "data" / ("raw" if DATA_VERSION == "v1" else f"raw_{DATA_VERSION}")
OUT_DIR = MODELS_DIR / ("output" if DATA_VERSION == "v1" else f"output_{DATA_VERSION}")
COHORT_DIR = OUT_DIR / "cohorts"
ARTIFACT_DIR = OUT_DIR / "artifacts"

DATA_START = pd.Timestamp("2024-07-01")
DATA_END = pd.Timestamp("2026-09-30")              # last day with complete claims (one stray claim on 2026-10-01)
SCORING_DATE = pd.Timestamp("2026-07-01")          # "today" for the UI; same index date as data/features

# ---------------------------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------------------------
# Member snapshots (used by the 90-day ED / 90-day admission models).
# ASSUMPTION: monthly index dates from the first date with a full 12-month lookback; train on
# snapshots whose 90-day outcome window closes before the test index date, test out-of-time on 2026-07-01.
SNAPSHOT_DATES = list(pd.date_range("2025-07-01", "2026-07-01", freq="MS"))
SNAPSHOT_TRAIN_LAST = pd.Timestamp("2026-04-01")   # 2026-04-01 + 90d = 2026-06-30 < test index
SNAPSHOT_TEST_DATE = SCORING_DATE

# 12-month cost: needs 12 months of features before and 12 months of outcome after the index date.
# Only 2025-07..2025-09 index dates satisfy both, so the cost model has no out-of-time test;
# ASSUMPTION: member-grouped 80/20 split instead.
COST_DATES = [pd.Timestamp("2025-07-01"), pd.Timestamp("2025-08-01"), pd.Timestamp("2025-09-01")]

# 30-day readmission: one row per inpatient discharge (episode, transfers merged), index = discharge date + 1 day.
# ASSUMPTION: CMS-style "unplanned" readmission = next episode with admit_type 1 (emergency) or 2 (urgent)
# starting 1-30 days after discharge; elective (3) readmissions are not positives. Discharges with final
# status 02 (transfer to another acute hospital) are excluded as index events.
READMIT_FIRST_DISCHARGE = pd.Timestamp("2025-06-30")   # index (discharge+1) >= 2025-07-01 -> full lookback
READMIT_LAST_DISCHARGE = DATA_END - pd.Timedelta(days=30)
READMIT_TEST_FROM = pd.Timestamp("2026-03-01")          # out-of-time test: discharges on/after this date

RANDOM_STATE = 42
VALID_FRACTION = 0.2      # member-grouped share of training rows used for early stopping, calibration, champion pick
TOP_K = 0.05              # precision@top 5%

# Target registry: name -> (cohort, label column, task)
TARGETS = {
    "readmit_30d":  ("readmission", "readmit_30d", "binary"),
    "ip_admit_90d": ("snapshot", "ip_admit_90d", "binary"),
    "ed_visit_90d": ("snapshot", "ed_visit_90d", "binary"),
    "cost_12mo":    ("cost", "cost_12mo", "tweedie"),
}

ID_COLS = ["member_id", "index_date"]
CATEGORICAL = ["gender", "ethnicity", "plan_type"]

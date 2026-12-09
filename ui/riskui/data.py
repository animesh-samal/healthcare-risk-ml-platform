"""Data access for the dashboard: feature table, labels and raw tables (pre-index only)."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

# healthcare_mock_data/ (parent of ui/). Override with RISKUI_DATA_ROOT.
DATA_ROOT = Path(os.environ.get("RISKUI_DATA_ROOT", Path(__file__).resolve().parents[2]))
FEATURES_DIR = DATA_ROOT / "data" / "features"
RAW_DIR = DATA_ROOT / "data" / "raw"
MODELS_DIR = DATA_ROOT / "models"

INDEX_DATE = pd.Timestamp("2026-07-01")  # prediction date; never show data on/after it

CONDITION_COLS_PREFIX = "has_"

LABS = {  # name -> (unit, abnormal rule text, low, high)
    "a1c": ("%", "≥ 6.5", None, 6.5),
    "egfr": ("mL/min/1.73m²", "< 60", 60, None),
    "bun": ("mg/dL", "> 20", None, 20),
    "creatinine": ("mg/dL", "> 1.3", None, 1.3),
    "hemoglobin": ("g/dL", "< 12", 12, None),
    "albumin": ("g/dL", "< 3.5", 3.5, None),
    "sodium": ("mmol/L", "< 135 or > 145", 135, 145),
}


def read_table(path_no_ext: Path) -> pd.DataFrame | None:
    """Read <path>.parquet if present (needs pyarrow), else <path>.csv, else None."""
    pq, csv = path_no_ext.with_suffix(".parquet"), path_no_ext.with_suffix(".csv")
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except ImportError:
            pass
    if csv.exists():
        return pd.read_csv(csv)
    return None


# ---------------------------------------------------------------- data / model versions
# v1 = data/raw + models/output (original generator); vN = data/raw_vN + models/output_vN.
DEFAULT_VERSION = os.environ.get("RISKUI_MODEL_VERSION", "v1")


def raw_dir(version: str) -> Path:
    return RAW_DIR if version == "v1" else DATA_ROOT / "data" / f"raw_{version}"


def model_dir(version: str) -> Path:
    return MODELS_DIR / ("output" if version == "v1" else f"output_{version}")


def available_versions() -> list[str]:
    vs = ["v1"]
    if MODELS_DIR.exists():
        for d in sorted(MODELS_DIR.glob("output_v*")):
            v = d.name.removeprefix("output_")
            if (d / "scores.parquet").exists() or (d / "scores.csv").exists():
                if raw_dir(v).exists():
                    vs.append(v)
    return vs


def current_version() -> str:
    v = st.session_state.get("data_version", DEFAULT_VERSION)
    return v if v in available_versions() else "v1"


def _v(version):
    return version or current_version()


@st.cache_data(show_spinner=False)
def _features(version: str) -> pd.DataFrame:
    # Versions other than v1 ship their own as-of-index feature table with the model outputs.
    snap = model_dir(version) / "cohorts" / "scoring.parquet"
    if version != "v1" and snap.exists():
        return pd.read_parquet(snap).drop(columns=["index_date"], errors="ignore")
    df = read_table(FEATURES_DIR / "member_features")
    enr = pd.read_csv(raw_dir(version) / "enrollment.csv", usecols=["member_id", "eff_date", "plan_type"])
    enr = enr.sort_values("eff_date").drop_duplicates("member_id", keep="last")
    return df.merge(enr[["member_id", "plan_type"]], on="member_id", how="left")


def load_features(version: str | None = None) -> pd.DataFrame:
    return _features(_v(version))


@st.cache_data(show_spinner=False)
def _labels(version: str) -> pd.DataFrame | None:
    # labels.csv was built from data/raw (v1); other versions carry labels in their scores file.
    return pd.read_csv(FEATURES_DIR / "labels.csv") if version == "v1" else None


def load_labels(version: str | None = None) -> pd.DataFrame | None:
    return _labels(_v(version))


@st.cache_data(show_spinner=False)
def _claims(version: str) -> pd.DataFrame:
    rd = raw_dir(version)
    ch = pd.read_csv(rd / "claims_header.csv", parse_dates=["service_from", "service_to"],
                     dtype={"discharge_status": "string"})
    ch = ch[ch["service_from"] < INDEX_DATE]
    dx = pd.read_csv(rd / "claims_dx.csv")
    prim = dx[dx["dx_seq"] == 1][["claim_id", "icd10"]].rename(columns={"icd10": "primary_dx"})
    return ch.merge(prim, on="claim_id", how="left")


def load_claims(version: str | None = None) -> pd.DataFrame:
    return _claims(_v(version))


@st.cache_data(show_spinner=False)
def _labs(version: str) -> pd.DataFrame:
    lb = pd.read_csv(raw_dir(version) / "labs.csv", parse_dates=["result_date"])
    return lb[lb["result_date"] < INDEX_DATE]


def load_labs(version: str | None = None) -> pd.DataFrame:
    return _labs(_v(version))


@st.cache_data(show_spinner=False)
def _vitals(version: str) -> pd.DataFrame:
    v = pd.read_csv(raw_dir(version) / "vitals.csv", parse_dates=["obs_date"])
    return v[v["obs_date"] < INDEX_DATE]


def load_vitals(version: str | None = None) -> pd.DataFrame:
    return _vitals(_v(version))


def condition_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(CONDITION_COLS_PREFIX) and c != "has_non_emergent_ed"]


def pretty_condition(col: str) -> str:
    return col.removeprefix("has_").replace("_", " ").capitalize().replace("Aids hiv", "AIDS/HIV")

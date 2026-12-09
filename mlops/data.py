"""Feature loading, the shared train/valid/test split, and the one preprocessing step every model sees.

The split is a deterministic hash of member_id, so any thread (models, Databricks, UI) gets the same
partition without sharing a file: hash bucket 0-59 train, 60-79 valid, 80-99 test.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from mlops import config
from mlops.config import CATEGORICAL, ID_COL, LABELS_PATH, NON_FEATURES

# Fixed category levels so training, batch scoring and REST requests encode identically.
CATEGORY_LEVELS = {
    "gender": ["F", "M"],
    "ethnicity": ["Hispanic or Latino", "Not Hispanic or Latino", "Unknown"],
    "plan_type": ["DSNP", "MAPD", "MEDICAID"],
}


def load_features(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.FEATURES_PATH)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_labels(path: str | Path = LABELS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_of(member_id: str) -> str:
    b = int(hashlib.md5(member_id.encode()).hexdigest(), 16) % 100
    return "train" if b < 60 else "valid" if b < 80 else "test"


def load_training_frame(task) -> pd.DataFrame:
    """Features + label + split column (train/valid/test). Accepts a TaskSpec (or a bare label for labels.csv)."""
    label = task if isinstance(task, str) else task.label
    cohort = None if isinstance(task, str) else task.cohort
    if cohort:
        df = pd.read_parquet(config.COHORT_DIR / cohort)
        # cohort split is train/test (test = out of time); carve valid out of train by member hash
        is_train = df["split"] == "train"
        bucket = df[ID_COL].map(lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 100)
        df["split"] = np.where(~is_train, "test", np.where(bucket < 75, "train", "valid"))
        return df.dropna(subset=[label]).reset_index(drop=True)
    df = load_features().merge(load_labels()[[ID_COL, label]], on=ID_COL, how="inner")
    df["split"] = df[ID_COL].map(split_of)
    return df


def feature_columns(df: pd.DataFrame, exclude=()) -> list[str]:
    drop = {ID_COL, *NON_FEATURES, *exclude}
    labels = set(load_labels().columns) - {ID_COL}
    return [c for c in df.columns if c not in drop and c not in labels]


def category_levels(df: pd.DataFrame) -> dict:
    levels = {}
    for c in [c for c in CATEGORICAL if c in df.columns]:
        fixed = CATEGORY_LEVELS.get(c)
        levels[c] = list(fixed) if fixed else sorted(df[c].dropna().astype(str).unique())
    return levels


def preprocess(df: pd.DataFrame, columns: list[str], levels: dict) -> pd.DataFrame:
    """Select model columns in training order, cast categoricals to fixed levels, everything else to float.
    Unknown category values become NaN (LightGBM treats them as missing) rather than failing a request."""
    X = df.reindex(columns=columns).copy()
    for c in columns:
        if c in levels:
            X[c] = pd.Categorical(X[c].astype("string"), categories=levels[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    return X

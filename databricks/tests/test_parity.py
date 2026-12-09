"""Local parity check: PySpark features vs the pandas output in data/features/.

Runs without Databricks (plain local Spark, CSVs read straight into the silver schemas):

    python -m venv .venv && .venv/bin/pip install "pyspark>=3.5" pandas pyarrow numpy
    .venv/bin/python databricks/tests/test_parity.py            # from healthcare_mock_data/

Exit code 0 when every column matches within tolerance (abs 1e-3, or 0.01 for amounts rounded to cents).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

HERE = Path(__file__).resolve().parent
DBX = HERE.parent
ROOT = DBX.parent                                   # healthcare_mock_data/
sys.path.insert(0, str(DBX / "src"))

from hcmp import reference_data as R                # noqa: E402
from hcmp.features import FEATURE_COLUMNS, build_labels, build_member_features  # noqa: E402
from hcmp.tables import SILVER, SOURCES             # noqa: E402

INDEX_DATE = "2026-07-01"


def check_reference_matches_pandas():
    spec = importlib.util.spec_from_file_location("ref_pandas", ROOT / "reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    for name in ["CHARLSON", "CHARLSON_HIERARCHY", "ICD_TO_HCC", "HCC_HIERARCHY", "NYU_ED_NON_EMERGENT",
                 "VITALS", "DISCHARGE_HOME", "DISCHARGE_SNF"]:
        assert getattr(ref, name) == getattr(R, name), f"reference_data.{name} drifted from reference.py"
    probes = [0, 1.3, 1.31, 3.5, 6.4, 6.5, 12, 20, 20.1, 60, 59.9, 134.9, 135, 145, 145.1, 300]
    for lab, (loinc, unit, lo, hi, inc) in R.LABS.items():
        assert ref.LABS[lab][:2] == (loinc, unit), lab
        for v in probes:
            ours = (lo is not None and v < lo) or (hi is not None and (v >= hi if inc else v > hi))
            assert bool(ref.LABS[lab][2](v)) == ours, f"lab rule mismatch {lab} at {v}"
    print("reference_data matches reference.py")


def load_silver(spark):
    t = {}
    for name in SOURCES:
        schema, _ = SILVER[name]
        df = spark.read.csv(str(ROOT / "data" / "raw" / f"{name}.csv"), header=True, schema=schema)
        if name in ("labs", "vitals"):
            df = df.withColumn("_row_id", F.monotonically_increasing_id())
        t[name] = df.cache()
    return t


def same_day_ties() -> dict[str, set[str]]:
    """Members whose most recent lab/vital in the 12-month window has several results on that day.

    pandas sort_values (quicksort) picks one of them arbitrarily; Spark picks the last ingested row. Either is a
    valid "most recent value", so differences on these members are reported but not counted as failures.
    """
    out = {}
    for name, date_col, name_col, prefix, suffix in (("labs", "result_date", "lab_name", "lab_", "_value"),
                                                     ("vitals", "obs_date", "vital_name", "vital_", "")):
        d = pd.read_csv(ROOT / "data" / "raw" / f"{name}.csv")
        d = d[(d[date_col] < INDEX_DATE) & (d[date_col] >= "2025-07-01")]
        last = d[d.groupby(["member_id", name_col])[date_col].transform("max") == d[date_col]]
        n = last.groupby(["member_id", name_col]).size()
        for (mid, test), k in n[n > 1].items():
            out.setdefault(f"{prefix}{test}{suffix}", set()).add(mid)
            if prefix == "lab_":
                out.setdefault(f"lab_{test}_abnormal", set()).add(mid)
    return out


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, what: str, ties: dict | None = None) -> int:
    ours, theirs = ours.set_index("member_id").sort_index(), theirs.set_index("member_id").sort_index()
    assert list(ours.index) == list(theirs.index), f"{what}: member sets differ"
    ties = ties or {}
    bad, tied = 0, 0
    for c in theirs.columns:
        a, b = ours[c], theirs[c]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            diff = ~((a == b) | (a.isna() & b.isna()))
        else:
            a, b = a.astype(float), b.astype(float)
            tol = 0.011 if ("paid" in c or "allowed" in c or c == "avg_ed_visit_cost") else 1.1e-3
            diff = ~(((a - b).abs() <= tol) | (a.isna() & b.isna()))
        excused = diff & diff.index.isin(list(ties.get(c, ())))
        tied += int(excused.sum())
        diff = diff & ~excused
        if diff.any():
            bad += 1
            ex = diff[diff].index[:3].tolist()
            print(f"  MISMATCH {what}.{c}: {int(diff.sum())} rows, e.g. "
                  + "; ".join(f"{m}: spark={ours.at[m, c]!r} pandas={theirs.at[m, c]!r}" for m in ex))
    print(f"{what}: {len(theirs.columns) - bad}/{len(theirs.columns)} columns match on {len(theirs)} members"
          + (f" ({tied} cell differences are same-day lab/vital ties, see same_day_ties)" if tied else ""))
    return bad


def main():
    check_reference_matches_pandas()
    spark = (SparkSession.builder.master("local[4]").appName("hcmp-parity")
             .config("spark.sql.shuffle.partitions", "8").config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t = load_silver(spark)

    feats = build_member_features(t, INDEX_DATE).toPandas()
    labels = build_labels(t, INDEX_DATE).toPandas()
    assert list(feats.columns) == ["member_id", "index_date"] + FEATURE_COLUMNS

    ref_f = pd.read_csv(ROOT / "data" / "features" / "member_features.csv")
    ref_l = pd.read_csv(ROOT / "data" / "features" / "labels.csv")
    bad = compare(feats.drop(columns="index_date"), ref_f, "member_features", same_day_ties())
    bad += compare(labels.drop(columns="index_date"), ref_l, "labels")
    spark.stop()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

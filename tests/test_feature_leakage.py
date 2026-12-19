"""Leakage tests for the risk-model features.

The strongest check there is: compute features as of an index date on the full history, then again on a copy where
every row dated on or after the index date has been deleted. If any feature reads the future, the two differ.
"""
import numpy as np
import pandas as pd
import pytest

from models import cohort

INDEX_DATES = ["2025-10-01", "2026-01-01", "2026-04-01"]


def _truncate(t, idx):
    idx = pd.Timestamp(idx)
    out = dict(t)
    ch = t["claims_header"]
    ch = ch[ch.service_from < idx].copy()
    # A stay still open on the index date: its real end and discharge status are not known yet.
    still_open = ch.service_to >= idx
    ch.loc[still_open, "service_to"] = idx + pd.Timedelta(days=1)
    ch.loc[still_open, "discharge_status"] = np.nan
    out["claims_header"] = ch
    out["claims_dx"] = t["claims_dx"][t["claims_dx"].service_from < idx]
    out["labs"] = t["labs"][t["labs"].result_date < idx]
    out["vitals"] = t["vitals"][t["vitals"].obs_date < idx]
    return out


def _assert_frames_equal(a, b):
    a, b = a.set_index("member_id").sort_index(), b.set_index("member_id").sort_index()
    assert list(a.index) == list(b.index)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=1e-9)


@pytest.mark.parametrize("idx", INDEX_DATES)
def test_features_ignore_everything_after_index_date(raw_tables, idx):
    full = cohort.features_at(raw_tables, idx)
    past_only = cohort.features_at(_truncate(raw_tables, idx), idx)
    _assert_frames_equal(full, past_only)


@pytest.mark.parametrize("idx", INDEX_DATES)
def test_features_ignore_scrambled_future(raw_tables, idx):
    """Same idea, with the future rewritten instead of deleted (costs x10, lab values shuffled)."""
    ts = pd.Timestamp(idx)
    t = {k: v.copy() for k, v in raw_tables.items()}
    fut = t["claims_header"].service_from >= ts
    t["claims_header"].loc[fut, ["paid_amt", "allowed_amt"]] *= 10
    lf = t["labs"].result_date >= ts
    t["labs"].loc[lf, "value"] = np.random.default_rng(0).permutation(t["labs"].loc[lf, "value"].to_numpy())
    _assert_frames_equal(cohort.features_at(raw_tables, idx), cohort.features_at(t, idx))


def test_open_stay_is_capped_at_index_date(raw_tables):
    """An inpatient stay that is still open on the index date counts only the days before it."""
    ch = raw_tables["claims_header"]
    ip = ch[ch.claim_type == "IP"]
    spans = ip[(ip.service_to - ip.service_from).dt.days >= 3].iloc[0]
    idx = spans.service_from + pd.Timedelta(days=2)
    f = cohort.features_at(raw_tables, idx, member_ids=[spans.member_id]).iloc[0]
    past = cohort.features_at(_truncate(raw_tables, idx), idx, member_ids=[spans.member_id]).iloc[0]
    assert f.ip_total_los_6mo == past.ip_total_los_6mo


def test_only_members_enrolled_on_index_date(raw_tables):
    idx = pd.Timestamp("2025-09-01")
    f = cohort.features_at(raw_tables, idx)
    enr = raw_tables["enrollment"].set_index("member_id").eff_date
    assert (enr.loc[f.member_id] <= idx).all()
    assert set(f.member_id) == set(enr.index[enr <= idx])


def test_feature_schema(raw_tables):
    f = cohort.features_at(raw_tables, "2026-01-01")
    assert list(f.columns) == ["member_id", "index_date", *cohort.FEATURES]
    assert len(cohort.FEATURES) == len(cohort.EXPECTED_COLUMNS) + 2  # + months_enrolled, plan_type
    assert f.member_id.is_unique


# --- the published feature table (build_features.py, index date 2026-07-01) --------------------------------------
def _bf_tables(t):
    """build_features.py joins claims_dx to the claim headers itself, so give it the raw claims_dx columns."""
    return t | {"claims_dx": t["claims_dx"][["claim_id", "dx_seq", "icd10"]]}


def test_published_feature_table_ignores_everything_after_index_date(full_tables):
    """All 5,000 members: only 8 stays span the index date, so a sample could miss them."""
    import build_features as bf
    full, _ = bf.build(_bf_tables(full_tables), write=False)
    past, _ = bf.build(_bf_tables(_truncate(full_tables, bf.IDX)), write=False)
    pd.testing.assert_frame_equal(full, past, check_dtype=False)


def test_published_feature_table_is_up_to_date():
    """data/features/member_features.csv must be what build_features.py produces from data/raw today."""
    import build_features as bf
    from conftest import ROOT
    fresh, _ = bf.build(write=False)
    saved = pd.read_csv(ROOT / "data" / "features" / "member_features.csv", index_col="member_id")
    num = fresh.select_dtypes("number").columns
    pd.testing.assert_frame_equal(fresh[num].astype(float), saved[num].astype(float), check_exact=False, rtol=1e-6)


def test_open_stay_does_not_borrow_an_older_discharge_status(full_tables):
    """M0000881 was discharged home in 2025 and is still in hospital on 2026-07-01. groupby().last() used to fill the
    open stay's missing discharge status from the 2025 stay; the index stay has no discharge yet."""
    import build_features as bf
    f = cohort.features_at(full_tables, "2026-07-01", member_ids=["M0000881"]).iloc[0]
    assert f.last_discharge_to_home == 0 and f.last_discharge_to_snf == 0
    assert f.days_since_last_ip_discharge == 0
    published, _ = bf.build(_bf_tables(full_tables), write=False)
    assert published.loc["M0000881", "last_discharge_to_home"] == 0

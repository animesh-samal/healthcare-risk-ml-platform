"""Rolling multi-index-date cohorts for the supervised models.

`features_at(tables, idx, member_ids)` recomputes the 101-column member feature table of
../build_features.py as of an arbitrary index date, with three changes:
  1. Stays are capped at the index date: an inpatient claim still open on the index date only counts
     the days before it, has no discharge status yet, and discharge labs must be dated before the index
     (build_features.py now applies the same cap; before, 8 stays spanning 2026-07-01 used post-index LOS and labs).
  2. `months_enrolled` (index - enrollment effective date) and `plan_type` are added, and members not yet
     enrolled on the index date are dropped.
  3. Everything is parameterised by the index date, so it can be run for many dates.

Three cohorts are written to output/cohorts/:
  snapshot.parquet     member x monthly index date -> ip_admit_90d, ed_visit_90d   (90-day outcomes)
  cost.parquet         member x index date 2025-07/08/09 -> cost_12mo              (paid in next 365 days)
  readmission.parquet  inpatient discharge -> readmit_30d                          (unplanned, 1-30 days)
  scoring.parquet      member as of SCORING_DATE (features only, used for the UI scores)

Run: python -m models.cohort   (from healthcare_mock_data/), or python models/cohort.py
"""
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # healthcare_mock_data/ for reference.py, build_features.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_features import EXPECTED_COLUMNS, bucket, condition_flags                  # noqa: E402
from reference import ICD_TO_HCC, HCC_HIERARCHY, NYU_ED_NON_EMERGENT, LABS, DISCHARGE_HOME, DISCHARGE_SNF  # noqa: E402
import config as C                                                                     # noqa: E402

FEATURES = EXPECTED_COLUMNS + ["months_enrolled", "plan_type"]


def load_tables():
    dates = {"members": ["birth_date"], "enrollment": ["eff_date"], "claims_header": ["service_from", "service_to"],
             "labs": ["result_date"], "vitals": ["obs_date"]}
    t = {n: pd.read_csv(C.RAW_DIR / f"{n}.csv", parse_dates=dates.get(n, False),
                        dtype={"admit_type": str, "discharge_status": str})
         for n in ["members", "enrollment", "claims_header", "claims_dx", "labs", "vitals"]}
    t["claims_dx"] = t["claims_dx"].merge(t["claims_header"][["claim_id", "member_id", "service_from", "claim_type"]],
                                          on="claim_id")
    return t


# ---------------------------------------------------------------------------------------------
# helpers (same logic as build_features.py, but with the index date passed in)
# ---------------------------------------------------------------------------------------------
def _count(c, since, name):
    return c[c.service_from >= since].groupby("member_id").size().rename(name)


def _agg(c, since, name, value, how):
    w = c[c.service_from >= since].groupby("member_id")[value]
    return (w.nunique() if how == "nunique" else w.sum()).rename(name)


def ip_episodes(ip):
    """Merge IP claims into episodes (a stay starting <= 1 day after the previous discharge is a transfer)."""
    ip = ip.sort_values(["member_id", "service_from"]).copy()
    prev_end = ip.groupby("member_id").service_to.shift()
    ip["new_ep"] = prev_end.isna() | (ip.service_from > prev_end + timedelta(days=1))
    ip["episode_no"] = ip.groupby("member_id").new_ep.cumsum()
    ep = ip.groupby(["member_id", "episode_no"]).agg(
        start=("service_from", "min"), end=("service_to", "max"), n_claims=("claim_id", "size"),
        admit_type=("admit_type", "first"), discharge_status=("discharge_status", "last"),
        has_proc=("procedure_code", lambda s: s.notna().any()), first_claim=("claim_id", "first")).reset_index()
    ep["los"] = (ep.end - ep.start).dt.days
    return ep


def _hcc_matrix(dx):
    """member x HCC presence after hierarchies (vectorised version of build_features.hcc_set)."""
    h = dx.icd10.map(lambda c: ICD_TO_HCC[c][0] if c in ICD_TO_HCC else None)
    m = pd.crosstab(dx.member_id[h.notna()], h[h.notna()]).clip(upper=1)
    for parent, children in HCC_HIERARCHY.items():
        if parent in m:
            for ch in children:
                if ch in m:
                    m.loc[m[parent] == 1, ch] = 0
    return m


def hcc_features(dx12, d6):
    weights = {h: w for h, w in ICD_TO_HCC.values()}
    all12 = _hcc_matrix(dx12)
    recent = _hcc_matrix(dx12[dx12.service_from >= d6]).reindex(index=all12.index, columns=all12.columns, fill_value=0)
    older = _hcc_matrix(dx12[dx12.service_from < d6]).reindex(index=all12.index, columns=all12.columns, fill_value=0)
    return pd.DataFrame({
        "claims_hcc_count": all12.sum(axis=1),
        "claims_hcc_weight": (all12 * pd.Series(weights)[all12.columns]).sum(axis=1).round(3),
        "claims_hcc_new_6mo": ((recent == 1) & (older == 0)).sum(axis=1),
    })


def latest_measure(df, date_col, name_col, prefix, since, idx):
    w = df[(df[date_col] < idx) & (df[date_col] >= since)].sort_values(date_col)
    return w.groupby(["member_id", name_col]).value.last().unstack().add_prefix(prefix)


# ---------------------------------------------------------------------------------------------
# features as of an index date
# ---------------------------------------------------------------------------------------------
def features_at(t, idx, member_ids=None):
    idx = pd.Timestamp(idx)
    d6, d12 = idx - pd.DateOffset(months=6), idx - pd.DateOffset(months=12)
    enr = t["enrollment"].set_index("member_id")
    members = t["members"].set_index("member_id")
    keep = enr.index[enr.eff_date <= idx]                       # enrolled on the index date
    if member_ids is not None:
        keep = keep.intersection(pd.Index(member_ids))
    members = members.loc[keep]

    ch = t["claims_header"]
    pre = ch[(ch.service_from < idx) & ch.member_id.isin(keep)].copy()
    # FIX 1: cap stays at the index date. A stay still open has no discharge yet.
    open_stay = pre.service_to >= idx
    pre.loc[open_stay, "service_to"] = idx
    pre.loc[open_stay, "discharge_status"] = np.nan
    dx = t["claims_dx"]
    dx = dx[(dx.service_from < idx) & dx.member_id.isin(keep)]
    dx12 = dx[dx.service_from >= d12]

    f = pd.DataFrame(index=members.index)
    f["age"] = ((idx - members.birth_date).dt.days // 365.25).astype(int)
    f["gender"], f["ethnicity"] = members.gender, members.ethnicity
    f["enrollment_hcc_risk_score"] = enr.prospective_risk_score
    # FIX 2: months enrolled and plan type
    f["months_enrolled"] = ((idx - enr.eff_date).dt.days / 30.4375).round(1).reindex(f.index)
    f["plan_type"] = enr.plan_type.reindex(f.index)

    ed, op, ip = (pre[pre.claim_type == k] for k in ("ED", "OP", "IP"))
    for days in (60, 90, 180):
        f = f.join(_count(ed, idx - timedelta(days=days), f"ed_visits_{days}d"))
    for label, since in (("6mo", d6), ("12mo", d12)):
        f = f.join([_count(ed, since, f"ed_visits_{label}"),
                    _agg(op, since, f"op_visits_{label}", "service_from", "nunique"),
                    _count(ip, since, f"ip_admits_{label}"),
                    _agg(ed, since, f"ed_paid_{label}", "paid_amt", "sum"),
                    _agg(op, since, f"op_paid_{label}", "paid_amt", "sum"),
                    _agg(ip, since, f"ip_paid_{label}", "paid_amt", "sum"),
                    _agg(pre, since, f"total_paid_{label}", "paid_amt", "sum"),
                    _agg(pre, since, f"total_allowed_{label}", "allowed_amt", "sum"),
                    _agg(pre, since, f"unique_providers_{label}", "rendering_provider_id", "nunique")])
        prim = dx[(dx.dx_seq == 1) & (dx.service_from >= since)]
        f = f.join(prim.groupby("member_id").icd10.nunique().rename(f"unique_primary_dx_{label}"))
        ip_w = ip[ip.service_from >= since]
        f = f.join(((ip_w.service_to - ip_w.service_from).dt.days).groupby(ip_w.member_id).sum()
                   .rename(f"ip_total_los_{label}"))
    f = f.join(ed.groupby("member_id").size().rename("total_ed_visits"))
    f["days_since_last_ed"] = (idx - ed.groupby("member_id").service_from.max()).dt.days

    ed12 = dx12[(dx12.claim_type == "ED") & (dx12.dx_seq == 1)].copy()
    ed12["p_ne"] = ed12.icd10.map(NYU_ED_NON_EMERGENT).astype(float)
    f = f.join(ed12.groupby("member_id").p_ne.mean().rename("avg_prob_non_emergent"))
    f = f.join((ed12.p_ne >= 0.5).groupby(ed12.member_id).any().astype(int).rename("has_non_emergent_ed"))

    ep = ip_episodes(ip)
    for label, since in (("6mo", d6), ("12mo", d12)):
        f = f.join(ep[ep.start >= since].groupby("member_id").size().rename(f"ip_episodes_{label}"))
    # tail(1), not last(): last() fills a still-open stay's missing discharge status from an earlier stay
    idx_ep = ep[ep.start >= d12].sort_values("start", kind="stable").groupby("member_id").tail(1).set_index("member_id")
    f["days_since_last_ip_discharge"] = (idx - ep.groupby("member_id").end.max()).dt.days.clip(lower=0)
    f["ip_episode_los_12mo"] = idx_ep.los
    f["last_discharge_to_home"] = idx_ep.discharge_status.isin(DISCHARGE_HOME).astype(int)
    f["last_discharge_to_snf"] = idx_ep.discharge_status.isin(DISCHARGE_SNF).astype(int)
    f["prior_admits_12mo"] = f.ip_admits_12mo.fillna(0) - idx_ep.n_claims.reindex(f.index).fillna(0)

    f = f.join(condition_flags(dx12))
    f = f.join(hcc_features(dx12, d6))
    demo = 0.25 + 0.006 * (f.age - 40).clip(lower=0) + np.where(f.gender == "M", 0.05, 0)
    f["hcc_risk_score"] = (demo + f.claims_hcc_weight.fillna(0)).round(3)

    labs = t["labs"][t["labs"].member_id.isin(keep)]
    f = f.join(latest_measure(labs, "result_date", "lab_name", "lab_", d12, idx).add_suffix("_value"))
    for name, (_, _, rule) in LABS.items():
        col = f"lab_{name}_value"
        if col not in f:
            f[col] = np.nan
        f[f"lab_{name}_abnormal"] = f[col].map(lambda x: int(rule(x)) if pd.notna(x) else 0)
    f = f.join(latest_measure(t["vitals"][t["vitals"].member_id.isin(keep)], "obs_date", "vital_name", "vital_", d12, idx))
    for c in EXPECTED_COLUMNS:
        if c.startswith("vital_") and c not in f:
            f[c] = np.nan

    keep_nan = {"days_since_last_ed", "days_since_last_ip_discharge", "avg_prob_non_emergent", "ip_episode_los_12mo",
                "enrollment_hcc_risk_score", "months_enrolled"} | {
        c for c in f if c.startswith(("lab_", "vital_")) and not c.endswith("_abnormal")}
    num = [c for c in f.select_dtypes("number") if c not in keep_nan]
    f[num] = f[num].fillna(0)
    f["avg_ed_visit_cost"] = (f.ed_paid_12mo / f.ed_visits_12mo.replace(0, np.nan)).round(2)

    los = f.ip_episode_los_12mo
    f["l_score"] = np.where(los.isna(), 0, bucket(los.fillna(0), [0, 1, 2, 3, 6, 13], [0, 1, 2, 3, 4, 5, 7]))
    f["a_score"] = np.where(idx_ep.admit_type.reindex(f.index) == "1", 3, 0)
    f["charlson_capped"] = np.where(f.charlson_raw_score >= 4, 5, f.charlson_raw_score)
    f["c_hcc_score"] = np.where(f.claims_hcc_count >= 4, 5, f.claims_hcc_count)
    f["e_score"] = f.ed_visits_6mo.clip(upper=4)
    f["lace_total"] = f.l_score + f.a_score + f.charlson_capped + f.e_score
    f["lace_c_hcc_total"] = f.l_score + f.a_score + f.c_hcc_score + f.e_score

    has_idx = f.index.isin(idx_ep.index)
    lab_all = labs[labs.result_date < idx]                      # FIX 1: no post-index discharge labs

    def discharge_lab(name):
        l = lab_all[lab_all.lab_name == name].reset_index(drop=True).merge(
            idx_ep[["end"]].rename_axis("member_id").reset_index(), on="member_id")
        l = l[(l.result_date <= l.end) & (l.result_date >= l.end - timedelta(days=7))]
        return l.sort_values("result_date").groupby("member_id").value.last().reindex(f.index)

    idx_dx = t["claims_dx"][t["claims_dx"].dx_seq == 1].set_index("claim_id").icd10
    f["h_score"] = (discharge_lab("hemoglobin") < 12).astype(int)
    f["o_score"] = np.where(idx_ep.first_claim.map(idx_dx).reindex(f.index).str.startswith("C", na=False), 2, 0)
    f["s_score"] = (discharge_lab("sodium") < 135).astype(int)
    f["p_score"] = idx_ep.has_proc.reindex(f.index).fillna(False).astype(int)
    f["i_score"] = idx_ep.admit_type.reindex(f.index).isin(["1", "2"]).astype(int)
    f["t_score"] = np.where(has_idx, bucket(f.prior_admits_12mo, [1, 5], [0, 2, 5]), 0)
    f["a_los_score"] = np.where(los >= 5, 2, 0)
    f["hospital_total"] = f[["h_score", "o_score", "s_score", "p_score", "i_score", "t_score", "a_los_score"]].sum(axis=1)

    f = f[FEATURES]
    f.index.name = "member_id"
    f = f.reset_index()
    f.insert(1, "index_date", idx)
    return f


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------
def outcome_window(ch, member_ids, idx, days):
    w = ch[(ch.service_from >= idx) & (ch.service_from < idx + timedelta(days=days)) & ch.member_id.isin(member_ids)]
    return w


def build_snapshot(t):
    ch = t["claims_header"]
    rows = []
    for idx in C.SNAPSHOT_DATES:
        f = features_at(t, idx)
        w = outcome_window(ch, f.member_id, idx, 90)
        f["ip_admit_90d"] = f.member_id.isin(w.member_id[w.claim_type == "IP"]).astype(int)
        f["ed_visit_90d"] = f.member_id.isin(w.member_id[w.claim_type == "ED"]).astype(int)
        f["split"] = np.where(idx == C.SNAPSHOT_TEST_DATE, "test", np.where(idx <= C.SNAPSHOT_TRAIN_LAST, "train", "gap"))
        rows.append(f)
        print(f"  snapshot {idx.date()}: {len(f):,} members, ip {f.ip_admit_90d.mean():.3f}, ed {f.ed_visit_90d.mean():.3f}")
    out = pd.concat(rows, ignore_index=True)
    return out[out.split != "gap"].reset_index(drop=True)   # 2026-05/06 windows overlap the test period


def build_cost(t):
    ch = t["claims_header"]
    rows = []
    for idx in C.COST_DATES:
        f = features_at(t, idx)
        w = outcome_window(ch, f.member_id, idx, 365)
        f["cost_12mo"] = w.groupby("member_id").paid_amt.sum().reindex(f.member_id).fillna(0).round(2).values
        rows.append(f)
        print(f"  cost {idx.date()}: {len(f):,} members, mean ${f.cost_12mo.mean():,.0f}, zero {np.mean(f.cost_12mo == 0):.3f}")
    out = pd.concat(rows, ignore_index=True)
    rng = np.random.default_rng(C.RANDOM_STATE)
    members = out.member_id.unique()
    test_members = set(rng.choice(members, size=int(0.2 * len(members)), replace=False))
    out["split"] = np.where(out.member_id.isin(test_members), "test", "train")
    return out


def discharges(t):
    """Inpatient episodes (transfers merged) with the unplanned 30-day readmission label."""
    ch = t["claims_header"]
    ep = ip_episodes(ch[ch.claim_type == "IP"])
    ep = ep.sort_values(["member_id", "start"])
    nxt = ep.groupby("member_id")[["start", "admit_type"]].shift(-1)
    gap = (nxt.start - ep.end).dt.days
    ep["readmit_30d"] = ((gap >= 1) & (gap <= 30) & nxt.admit_type.isin(["1", "2"])).astype(int)
    ep["readmit_30d_any"] = ((gap >= 1) & (gap <= 30)).astype(int)    # incl. planned, for reference
    return ep


def build_readmission(t):
    ep = discharges(t)
    ep = ep[(ep.end >= C.READMIT_FIRST_DISCHARGE) & (ep.end <= C.READMIT_LAST_DISCHARGE) & (ep.discharge_status != "02")]
    ep = ep.assign(index_date=ep.end + timedelta(days=1))
    rows = []
    for idx, g in ep.groupby("index_date"):
        f = features_at(t, idx, g.member_id.unique())
        rows.append(f.merge(g[["member_id", "end", "readmit_30d", "readmit_30d_any"]], on="member_id"))
    out = pd.concat(rows, ignore_index=True).rename(columns={"end": "discharge_date"})
    out["split"] = np.where(out.discharge_date >= C.READMIT_TEST_FROM, "test", "train")
    print(f"  readmission: {len(out):,} discharges, unplanned 30d rate {out.readmit_30d.mean():.3f} "
          f"(any {out.readmit_30d_any.mean():.3f}); test {int((out.split == 'test').sum())}")
    return out


def build_scoring(t):
    """Features for every enrolled member at SCORING_DATE, plus the readmission rows to score:
    members discharged in the 30 days before SCORING_DATE, featurised as of their own discharge."""
    snap = features_at(t, C.SCORING_DATE)
    ep = discharges(t)
    recent = ep[(ep.end < C.SCORING_DATE) & (ep.end >= C.SCORING_DATE - timedelta(days=30)) & (ep.discharge_status != "02")]
    recent = recent.sort_values("end").groupby("member_id").last().reset_index()
    rows = [features_at(t, e + timedelta(days=1), g.member_id).merge(
        g[["member_id", "end", "readmit_30d"]], on="member_id") for e, g in recent.groupby("end")]
    readmit = pd.concat(rows, ignore_index=True).rename(columns={"end": "discharge_date"})
    return snap, readmit


def main():
    C.COHORT_DIR.mkdir(parents=True, exist_ok=True)
    t = load_tables()
    print("building cohorts ...")
    for name, fn in (("readmission", build_readmission), ("snapshot", build_snapshot), ("cost", build_cost)):
        df = fn(t)
        df.to_parquet(C.COHORT_DIR / f"{name}.parquet", index=False)
    snap, readmit = build_scoring(t)
    snap.to_parquet(C.COHORT_DIR / "scoring.parquet", index=False)
    readmit.to_parquet(C.COHORT_DIR / "scoring_readmission.parquet", index=False)
    print(f"  scoring: {len(snap):,} members, {len(readmit)} recent discharges")


if __name__ == "__main__":
    main()

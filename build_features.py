"""Derive the member-level feature table (one row per member as of INDEX_DATE) from raw tables.

Every feature uses only data dated before INDEX_DATE (no leakage): a stay still open on the index date is capped at it
and has no discharge status, and discharge labs must also be dated before it (tests/test_feature_leakage.py).
Outcome labels use the 90 days on/after INDEX_DATE and are written to a separate file.

Outputs (data/features/):
  member_features.csv / .parquet   the 100 requested columns (+ member_id)
  labels.csv                       ip_admit_next_90d, ed_visit_next_90d, total_paid_next_90d
"""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from generate_raw import INDEX_DATE
from reference import (CHARLSON, CHARLSON_HIERARCHY, ICD_TO_HCC, HCC_HIERARCHY, NYU_ED_NON_EMERGENT,
                       LABS, DISCHARGE_HOME, DISCHARGE_SNF)

ROOT = Path(__file__).parent
IDX = pd.Timestamp(INDEX_DATE)
D6, D12 = IDX - pd.DateOffset(months=6), IDX - pd.DateOffset(months=12)

EXPECTED_COLUMNS = """claims_hcc_weight age days_since_last_ed op_paid_6mo charlson_raw_score enrollment_hcc_risk_score
unique_providers_12mo has_dementia gender has_congestive_heart_failure unique_primary_dx_12mo total_allowed_6mo
ip_total_los_6mo lab_albumin_value lab_hemoglobin_value ip_episodes_6mo op_paid_12mo unique_providers_6mo lab_bun_value
avg_ed_visit_cost vital_bmi has_diabetes_uncomplicated last_discharge_to_home ip_total_los_12mo total_paid_12mo
total_allowed_12mo ed_visits_60d unique_primary_dx_6mo has_peripheral_vascular_disease avg_prob_non_emergent
has_metastatic_solid_tumor lab_sodium_value lab_creatinine_value op_visits_6mo ed_visits_90d vital_heart_rate
total_paid_6mo charlson_capped lab_egfr_value op_visits_12mo has_rheumatic_disease claims_hcc_new_6mo
vital_oxygen_saturation condition_count ed_paid_12mo has_non_emergent_ed ethnicity days_since_last_ip_discharge
vital_temperature has_diabetes_end_organ_damage vital_bp_diastolic total_ed_visits lace_c_hcc_total lab_a1c_value
vital_weight claims_hcc_count ed_paid_6mo vital_bp_systolic hospital_total vital_respiratory_rate ed_visits_12mo
ip_paid_12mo ip_paid_6mo has_chronic_pulmonary_disease ip_episode_los_12mo has_cerebrovascular_disease hcc_risk_score
ed_visits_180d lace_total has_mild_liver_disease e_score has_renal_disease l_score has_myocardial_infarction
has_malignancy lab_a1c_abnormal p_score lab_egfr_abnormal a_score lab_bun_abnormal last_discharge_to_snf t_score
lab_hemoglobin_abnormal has_hemiplegia a_los_score lab_albumin_abnormal has_moderate_severe_liver_disease
has_peptic_ulcer_disease ip_admits_12mo lab_sodium_abnormal o_score ip_admits_6mo prior_admits_12mo ed_visits_6mo
ip_episodes_12mo lab_creatinine_abnormal has_aids_hiv c_hcc_score h_score s_score i_score""".split()


def load():
    raw = ROOT / "data" / "raw"
    dates = {"members": ["birth_date"], "enrollment": ["eff_date"], "claims_header": ["service_from", "service_to"],
             "labs": ["result_date"], "vitals": ["obs_date"]}
    t = {n: pd.read_csv(raw / f"{n}.csv", parse_dates=dates.get(n, False),
                        dtype={"admit_type": str, "discharge_status": str})
         for n in ["members", "enrollment", "claims_header", "claims_dx", "labs", "vitals"]}
    return t


def window_agg(c, since, name, value=None, how="count"):
    """Aggregate claims frame `c` per member for service_from >= since."""
    w = c[c.service_from >= since]
    g = w.groupby("member_id")
    if how == "count":
        return g.size().rename(name)
    if how == "nunique":
        return g[value].nunique().rename(name)
    return g[value].sum().rename(name)


def ip_episodes(ip):
    """Merge IP claims into episodes: a stay starting <= 1 day after the prior discharge is a transfer."""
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


def condition_flags(dx12):
    code_to_cond = {code: c for c, (codes, _) in CHARLSON.items() for code in codes}
    dx12 = dx12.assign(cond=dx12.icd10.map(code_to_cond)).dropna(subset=["cond"])
    flags = pd.crosstab(dx12.member_id, dx12.cond).clip(upper=1)
    for c in CHARLSON:
        if c not in flags:
            flags[c] = 0
    scored = flags.copy()
    for parent, child in CHARLSON_HIERARCHY.items():
        scored.loc[scored[parent] == 1, child] = 0
    raw_score = sum(scored[c] * w for c, (_, w) in CHARLSON.items())
    flags = flags[list(CHARLSON)].add_prefix("has_")
    flags["charlson_raw_score"] = raw_score
    flags["condition_count"] = flags[[f"has_{c}" for c in CHARLSON]].sum(axis=1)
    return flags


def hcc_set(codes):
    hccs = {ICD_TO_HCC[c][0] for c in codes if c in ICD_TO_HCC}
    for parent, children in HCC_HIERARCHY.items():
        if parent in hccs:
            hccs -= set(children)
    return hccs


def hcc_features(dx_dated):
    weights = {h: w for h, w in ICD_TO_HCC.values()}
    rows = {}
    for mid, g in dx_dated.groupby("member_id"):
        all12 = hcc_set(g.icd10)
        recent = hcc_set(g.loc[g.service_from >= D6, "icd10"])
        older = hcc_set(g.loc[g.service_from < D6, "icd10"])
        rows[mid] = dict(claims_hcc_count=len(all12), claims_hcc_weight=round(sum(weights[h] for h in all12), 3),
                         claims_hcc_new_6mo=len(recent - older))
    return pd.DataFrame.from_dict(rows, orient="index")


def latest_measure(df, date_col, name_col, prefix, since):
    w = df[(df[date_col] < IDX) & (df[date_col] >= since)].sort_values(date_col)
    last = w.groupby(["member_id", name_col]).value.last().unstack()
    return last.add_prefix(prefix)


def bucket(x, edges, scores):
    """Map x to scores[i] for the first edge with x <= edges[i], else scores[-1]."""
    return np.select([x <= e for e in edges], scores[:-1], scores[-1])


def build(t=None, write=True):
    """Features and labels as of INDEX_DATE. `t` defaults to the raw tables on disk; write=False skips the files."""
    t = load() if t is None else t
    members = t["members"].set_index("member_id")
    ch = t["claims_header"]
    pre = ch[ch.service_from < IDX].copy()
    # A stay still open on the index date: count only the days before it, and its discharge is not known yet.
    open_stay = pre.service_to >= IDX
    pre.loc[open_stay, "service_to"] = IDX
    pre.loc[open_stay, "discharge_status"] = np.nan
    dx = t["claims_dx"].merge(ch[["claim_id", "member_id", "service_from", "claim_type"]], on="claim_id")
    dx12 = dx[(dx.service_from < IDX) & (dx.service_from >= D12)]

    f = pd.DataFrame(index=members.index)
    f["age"] = ((IDX - members.birth_date).dt.days // 365.25).astype(int)
    f["gender"], f["ethnicity"] = members.gender, members.ethnicity
    f["enrollment_hcc_risk_score"] = t["enrollment"].set_index("member_id").prospective_risk_score

    # --- utilisation counts and cost by setting ---
    ed, op, ip = (pre[pre.claim_type == k] for k in ("ED", "OP", "IP"))
    for days in (60, 90, 180):
        f = f.join(window_agg(ed, IDX - timedelta(days=days), f"ed_visits_{days}d"))
    for label, since in (("6mo", D6), ("12mo", D12)):
        f = f.join([window_agg(ed, since, f"ed_visits_{label}"),
                    window_agg(op, since, f"op_visits_{label}", "service_from", "nunique"),
                    window_agg(ip, since, f"ip_admits_{label}"),
                    window_agg(ed, since, f"ed_paid_{label}", "paid_amt", "sum"),
                    window_agg(op, since, f"op_paid_{label}", "paid_amt", "sum"),
                    window_agg(ip, since, f"ip_paid_{label}", "paid_amt", "sum"),
                    window_agg(pre, since, f"total_paid_{label}", "paid_amt", "sum"),
                    window_agg(pre, since, f"total_allowed_{label}", "allowed_amt", "sum"),
                    window_agg(pre, since, f"unique_providers_{label}", "rendering_provider_id", "nunique")])
        prim = dx[(dx.dx_seq == 1) & (dx.service_from < IDX) & (dx.service_from >= since)]
        f = f.join(prim.groupby("member_id").icd10.nunique().rename(f"unique_primary_dx_{label}"))
        ip_w = ip[ip.service_from >= since]
        f = f.join(((ip_w.service_to - ip_w.service_from).dt.days).groupby(ip_w.member_id).sum()
                   .rename(f"ip_total_los_{label}"))
    f = f.join(ed.groupby("member_id").size().rename("total_ed_visits"))
    f["days_since_last_ed"] = (IDX - ed.groupby("member_id").service_from.max()).dt.days

    # --- avoidable ED (NYU algorithm) ---
    ed12 = dx12[(dx12.claim_type == "ED") & (dx12.dx_seq == 1)].copy()
    ed12["p_ne"] = ed12.icd10.map(NYU_ED_NON_EMERGENT)
    f = f.join(ed12.groupby("member_id").p_ne.mean().rename("avg_prob_non_emergent"))
    f = f.join((ed12.p_ne >= 0.5).groupby(ed12.member_id).any().astype(int).rename("has_non_emergent_ed"))

    # --- inpatient episodes + index admission (most recent episode in 12mo) ---
    ep = ip_episodes(ip)
    for label, since in (("6mo", D6), ("12mo", D12)):
        f = f.join(ep[ep.start >= since].groupby("member_id").size().rename(f"ip_episodes_{label}"))
    ep12 = ep[ep.start >= D12]
    # tail(1), not last(): last() takes each column's last non-null value, so a still-open stay (no discharge status)
    # would borrow the discharge status of an earlier stay.
    idx_ep = ep12.sort_values("start", kind="stable").groupby("member_id").tail(1).set_index("member_id")
    # 0 = still inpatient on the index date
    f["days_since_last_ip_discharge"] = (IDX - ep.groupby("member_id").end.max()).dt.days.clip(lower=0)
    f["ip_episode_los_12mo"] = idx_ep.los
    f["last_discharge_to_home"] = idx_ep.discharge_status.isin(DISCHARGE_HOME).astype(int)
    f["last_discharge_to_snf"] = idx_ep.discharge_status.isin(DISCHARGE_SNF).astype(int)
    f["prior_admits_12mo"] = f.ip_admits_12mo.fillna(0) - idx_ep.n_claims.reindex(f.index).fillna(0)

    # --- comorbidity: Charlson + HCC ---
    f = f.join(condition_flags(dx12))
    f = f.join(hcc_features(dx12))
    demo = 0.25 + 0.006 * (f.age - 40).clip(lower=0) + np.where(f.gender == "M", 0.05, 0)
    f["hcc_risk_score"] = (demo + f.claims_hcc_weight.fillna(0)).round(3)

    # --- labs & vitals: most recent value in the 12 months before index ---
    f = f.join(latest_measure(t["labs"], "result_date", "lab_name", "lab_", D12).add_suffix("_value"))
    for name, (_, _, rule) in LABS.items():
        v = f[f"lab_{name}_value"]
        f[f"lab_{name}_abnormal"] = v.map(lambda x: int(rule(x)) if pd.notna(x) else 0)
    f = f.join(latest_measure(t["vitals"], "obs_date", "vital_name", "vital_", D12))

    # zero-fill counts/costs/flags; leave "days since", averages, labs, vitals as NaN when not observed
    keep_nan = {"days_since_last_ed", "days_since_last_ip_discharge", "avg_prob_non_emergent", "ip_episode_los_12mo",
                "enrollment_hcc_risk_score"} | {c for c in f if c.startswith(("lab_", "vital_")) and not c.endswith("_abnormal")}
    num = [c for c in f.select_dtypes("number") if c not in keep_nan]
    f[num] = f[num].fillna(0)
    f["avg_ed_visit_cost"] = (f.ed_paid_12mo / f.ed_visits_12mo.replace(0, np.nan)).round(2)

    # --- LACE (index = most recent IP episode in last 12mo; 0 if none) ---
    los = f.ip_episode_los_12mo
    f["l_score"] = np.where(los.isna(), 0, bucket(los.fillna(0), [0, 1, 2, 3, 6, 13], [0, 1, 2, 3, 4, 5, 7]))
    f["a_score"] = np.where(idx_ep.admit_type.reindex(f.index) == "1", 3, 0)
    f["charlson_capped"] = np.where(f.charlson_raw_score >= 4, 5, f.charlson_raw_score)
    f["c_hcc_score"] = np.where(f.claims_hcc_count >= 4, 5, f.claims_hcc_count)
    f["e_score"] = f.ed_visits_6mo.clip(upper=4)
    f["lace_total"] = f.l_score + f.a_score + f.charlson_capped + f.e_score
    f["lace_c_hcc_total"] = f.l_score + f.a_score + f.c_hcc_score + f.e_score

    # --- HOSPITAL score, measured at the index discharge ---
    has_idx = f.index.isin(idx_ep.index)
    labs = t["labs"][t["labs"].result_date < IDX]      # no post-index discharge labs
    def discharge_lab(name):
        l = labs[labs.lab_name == name].merge(idx_ep[["end"]], left_on="member_id", right_index=True)
        l = l[(l.result_date <= l.end) & (l.result_date >= l.end - timedelta(days=7))]
        return l.sort_values("result_date", kind="stable").groupby("member_id").value.last().reindex(f.index)
    idx_dx = dx[dx.dx_seq == 1].set_index("claim_id").icd10
    f["h_score"] = (discharge_lab("hemoglobin") < 12).astype(int)
    f["o_score"] = np.where(idx_ep.first_claim.map(idx_dx).reindex(f.index).str.startswith("C", na=False), 2, 0)
    f["s_score"] = (discharge_lab("sodium") < 135).astype(int)
    f["p_score"] = idx_ep.has_proc.reindex(f.index).fillna(False).astype(int)
    f["i_score"] = idx_ep.admit_type.reindex(f.index).isin(["1", "2"]).astype(int)
    f["t_score"] = np.where(has_idx, bucket(f.prior_admits_12mo, [1, 5], [0, 2, 5]), 0)
    f["a_los_score"] = np.where(los >= 5, 2, 0)
    f["hospital_total"] = f[["h_score", "o_score", "s_score", "p_score", "i_score", "t_score", "a_los_score"]].sum(axis=1)

    missing = set(EXPECTED_COLUMNS) - set(f.columns)
    assert not missing, f"missing columns: {missing}"
    f = f[EXPECTED_COLUMNS].round(3)
    int_cols = [c for c in f.select_dtypes("number") if (f[c].dropna() % 1 == 0).all() and not c.startswith(("lab_", "vital_"))
                and c not in keep_nan and "paid" not in c and "allowed" not in c]
    f[int_cols] = f[int_cols].astype(int)

    # --- outcome labels: next 90 days after index ---
    post = ch[(ch.service_from >= IDX) & (ch.service_from < IDX + timedelta(days=90))]
    labels = pd.DataFrame(index=f.index)
    labels["ip_admit_next_90d"] = post[post.claim_type == "IP"].groupby("member_id").size().reindex(f.index).fillna(0).gt(0).astype(int)
    labels["ed_visit_next_90d"] = post[post.claim_type == "ED"].groupby("member_id").size().reindex(f.index).fillna(0).gt(0).astype(int)
    labels["total_paid_next_90d"] = post.groupby("member_id").paid_amt.sum().reindex(f.index).fillna(0).round(2)

    f.index.name = labels.index.name = "member_id"
    if not write:
        return f, labels
    out = ROOT / "data" / "features"
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / "member_features.csv")
    f.to_parquet(out / "member_features.parquet")
    labels.to_csv(out / "labels.csv")
    print(f"features: {f.shape}, labels: {labels.shape}")
    return f, labels


if __name__ == "__main__":
    build()

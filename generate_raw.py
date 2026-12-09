"""Generate mock RAW healthcare data (the source tables the feature table is derived from).

Outputs (data/raw/):
  members.csv       one row per member (demographics)
  enrollment.csv    eligibility spans + CMS-supplied prospective risk score
  claims_header.csv one row per claim (IP / ED / OP), dates, provider, $ amounts
  claims_dx.csv     one row per claim diagnosis (ICD-10), seq 1 = primary
  labs.csv          lab results (LOINC), long format
  vitals.csv        vital signs, long format

A hidden per-member "frailty" drives comorbidities, utilisation, cost and labs so the
derived features correlate the way real data does.

Usage: python generate_raw.py [--members 5000] [--seed 42]
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from reference import CHARLSON, ICD_TO_HCC, NYU_ED_NON_EMERGENT, GENERIC_OP_DX, LABS, VITALS

DATA_START = date(2024, 7, 1)
INDEX_DATE = date(2026, 7, 1)      # prediction ("as-of") date
DATA_END = date(2026, 9, 30)       # 90 days after index, used for outcome labels
SPAN_DAYS = (DATA_END - DATA_START).days

# Base log-odds per condition (tuned for adult Medicaid/Medicare-like prevalence)
CONDITION_BASE = {
    "myocardial_infarction": -3.2, "congestive_heart_failure": -2.6,
    "peripheral_vascular_disease": -3.0, "cerebrovascular_disease": -3.0,
    "dementia": -3.6, "chronic_pulmonary_disease": -2.0, "rheumatic_disease": -3.6,
    "peptic_ulcer_disease": -3.8, "mild_liver_disease": -3.2, "diabetes_uncomplicated": -1.6,
    "hemiplegia": -4.4, "renal_disease": -2.8, "malignancy": -3.0, "aids_hiv": -5.0,
}
ACUTE_IP_DX = ["J18.9", "A41.9", "N17.9", "K85.90", "I48.91", "S72.001A"]
ED_ACUTE_DX = list(NYU_ED_NON_EMERGENT)[:10]  # symptom/injury codes (non-chronic)
PROCEDURE_CODES =["0SR90J9", "02703ZZ", "0DTJ4ZZ", "0QS604Z"]  # ICD-10-PCS samples


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rand_date(rng, start=DATA_START, end=DATA_END):
    return start + timedelta(days=int(rng.integers(0, (end - start).days)))


def gen_member(rng, mid, providers, facilities):
    age = int(np.clip(rng.choice([rng.normal(45, 14), rng.normal(74, 9)], p=[0.55, 0.45]), 18, 98))
    gender = rng.choice(["F", "M"], p=[0.55, 0.45])
    ethnicity = rng.choice(["Not Hispanic or Latino", "Hispanic or Latino", "Unknown"], p=[0.72, 0.2, 0.08])
    frailty = rng.normal(0, 1) + 0.03 * (age - 55)

    # --- comorbidities, with clinically consistent nesting ---
    conds = {c for c, b in CONDITION_BASE.items() if rng.random() < sigmoid(b + 0.9 * frailty)}
    if "diabetes_uncomplicated" in conds and rng.random() < 0.35:
        conds.add("diabetes_end_organ_damage")
    if "malignancy" in conds and rng.random() < 0.25:
        conds.add("metastatic_solid_tumor")
    if "mild_liver_disease" in conds and rng.random() < 0.25:
        conds.add("moderate_severe_liver_disease")
    if "cerebrovascular_disease" in conds and rng.random() < 0.2:
        conds.add("hemiplegia")

    # each condition gets one ICD code and a "first coded" date (some pre-date the data)
    cond_codes = {}
    for c in conds:
        code = rng.choice(CHARLSON[c][0])
        if c == "diabetes_end_organ_damage":
            cond_codes.pop("diabetes_uncomplicated", None)  # coded as the complicated form
        if c == "diabetes_uncomplicated" and "diabetes_end_organ_damage" in conds:
            continue
        onset = DATA_START if rng.random() < 0.7 else rand_date(rng, DATA_START, INDEX_DATE)
        cond_codes[c] = (code, onset)
    n_cond = len(cond_codes)

    eff = DATA_START if rng.random() < 0.85 else rand_date(rng, DATA_START, date(2025, 12, 31))
    member = dict(member_id=mid, birth_date=date(INDEX_DATE.year - age, rng.integers(1, 13), rng.integers(1, 28)),
                  gender=gender, ethnicity=ethnicity, zip3=f"{rng.integers(100, 999)}")

    prior_weight = sum(ICD_TO_HCC.get(code, ("", 0))[1] for code, onset in cond_codes.values()
                       if onset < date(2025, 7, 1))
    demo = 0.25 + 0.006 * max(age - 40, 0) + (0.05 if gender == "M" else 0)
    enrollment = dict(member_id=mid, eff_date=eff, term_date=None, plan_type=rng.choice(["MEDICAID", "MAPD", "DSNP"]),
                      prospective_risk_score=round(max(0.2, (demo + prior_weight) * rng.normal(1, 0.12)), 3))

    span_years = (DATA_END - eff).days / 365.25
    panel = list(rng.choice(providers, size=2 + rng.poisson(0.6 * n_cond + 1), replace=False))
    claims, dxs, labs, vitals = [], [], [], []

    def active_codes(d):
        return [code for code, onset in cond_codes.values() if onset <= d]

    def add_claim(ctype, start, end, primary, provider, facility, allowed, admit_type=None,
                  dc_status=None, proc=None, p_secondary=0.7):
        cid = f"CLM{mid[1:]}{len(claims):04d}"
        paid = 0.0 if rng.random() < 0.04 else round(allowed * rng.uniform(0.78, 0.97), 2)
        claims.append(dict(claim_id=cid, member_id=mid, claim_type=ctype, service_from=start, service_to=end,
                           admit_type=admit_type, discharge_status=dc_status, rendering_provider_id=provider,
                           facility_id=facility, procedure_code=proc, allowed_amt=round(allowed, 2), paid_amt=paid))
        dxs.append(dict(claim_id=cid, dx_seq=1, icd10=primary))
        seq = 2
        for code in active_codes(start):
            if code != primary and rng.random() < p_secondary:
                dxs.append(dict(claim_id=cid, dx_seq=seq, icd10=code))
                seq += 1
        return cid

    # --- outpatient / professional visits ---
    for _ in range(rng.poisson(np.exp(1.3 + 0.35 * frailty + 0.12 * n_cond) * span_years)):
        d = rand_date(rng, eff)
        codes = active_codes(d)
        primary = rng.choice(codes) if codes and rng.random() < 0.6 else rng.choice(GENERIC_OP_DX)
        add_claim("OP", d, d, primary, rng.choice(panel), None, rng.lognormal(5.0, 0.7))
        if rng.random() < 0.6:  # vitals captured at most office visits
            vitals.extend(gen_vitals(rng, mid, d, age, gender, frailty, conds))

    # --- emergency department visits ---
    for _ in range(rng.poisson(np.exp(-1.1 + 0.5 * frailty + 0.15 * n_cond) * span_years)):
        d = rand_date(rng, eff)
        codes = active_codes(d)
        chronic = [c for c in codes if c in NYU_ED_NON_EMERGENT]
        if chronic and rng.random() < 0.35:
            primary = rng.choice(chronic)
        else:
            primary = rng.choice(ED_ACUTE_DX)
        add_claim("ED", d, d, primary, rng.choice(providers), rng.choice(facilities), rng.lognormal(7.0, 0.6))

    # --- inpatient stays (with occasional same-day transfers -> one "episode", two "admits") ---
    for _ in range(rng.poisson(np.exp(-2.3 + 0.6 * frailty + 0.2 * n_cond) * span_years)):
        d = rand_date(rng, eff)
        los = 1 + rng.poisson(np.exp(0.9 + 0.2 * max(frailty, 0)))
        codes = active_codes(d)
        primary = rng.choice(codes) if codes and rng.random() < 0.55 else rng.choice(ACUTE_IP_DX)
        p_snf = sigmoid(-2.5 + 0.04 * (age - 65) + 0.5 * frailty)
        status = rng.choice(["01", "06", "03"], p=[(1 - p_snf) * 0.8, (1 - p_snf) * 0.2, p_snf])
        admit_type = "1" if rng.random() < 0.72 else rng.choice(["2", "3"])
        proc = rng.choice(PROCEDURE_CODES) if rng.random() < (0.55 if admit_type == "3" else 0.25) else None
        fac = rng.choice(facilities)
        transfer = rng.random() < 0.06
        add_claim("IP", d, d + timedelta(days=int(los)), primary, rng.choice(providers), fac,
                  rng.lognormal(9.2 + 0.08 * los, 0.4), admit_type, "02" if transfer else status, proc, 0.9)
        if transfer:
            d2 = d + timedelta(days=int(los))
            add_claim("IP", d2, d2 + timedelta(days=int(1 + rng.poisson(3))), primary, rng.choice(providers),
                      rng.choice(facilities), rng.lognormal(9.0, 0.4), "1", status, None, 0.9)
        labs.extend(gen_labs(rng, mid, d + timedelta(days=int(los)), age, gender, frailty, conds))  # discharge labs

    # --- routine outpatient labs ---
    if rng.random() < sigmoid(0.6 + 0.6 * frailty):
        for _ in range(1 + rng.poisson(1.5)):
            labs.extend(gen_labs(rng, mid, rand_date(rng, eff), age, gender, frailty, conds, p_each=0.6))

    return member, enrollment, claims, dxs, labs, vitals


def gen_labs(rng, mid, d, age, gender, frailty, conds, p_each=0.9):
    renal = "renal_disease" in conds
    egfr = np.clip(rng.normal(95 - 0.6 * max(age - 40, 0) - (45 if renal else 0), 10), 5, 130)
    vals = {
        "a1c": rng.normal(5.4 + (1.9 if "diabetes_uncomplicated" in conds or "diabetes_end_organ_damage" in conds else 0)
                          + (0.9 if "diabetes_end_organ_damage" in conds else 0), 0.6),
        "egfr": egfr,
        "creatinine": np.clip(0.95 * (90 / egfr) ** 0.95 * rng.normal(1, 0.08), 0.4, 12),
        "bun": np.clip(rng.normal(14 + (18 if renal else 0) + (5 if "congestive_heart_failure" in conds else 0), 4), 4, 120),
        "hemoglobin": rng.normal(14.0 - (1.2 if gender == "F" else 0) - (1.5 if renal else 0)
                                 - (1.3 if "malignancy" in conds else 0) - 0.3 * max(frailty, 0), 1.1),
        "albumin": np.clip(rng.normal(4.1 - 0.25 * max(frailty, 0) - (0.6 if "moderate_severe_liver_disease" in conds else 0), 0.35), 1.5, 5.2),
        "sodium": rng.normal(139.5 - (2.5 if "congestive_heart_failure" in conds else 0)
                             - (2.5 if "moderate_severe_liver_disease" in conds else 0), 2.8),
    }
    out = []
    for name, v in vals.items():
        if rng.random() < p_each:
            loinc, unit, _ = LABS[name]
            out.append(dict(member_id=mid, result_date=d, loinc=loinc, lab_name=name, value=round(float(v), 2), unit=unit))
    return out


def gen_vitals(rng, mid, d, age, gender, frailty, conds):
    height = rng.normal(1.63 if gender == "F" else 1.76, 0.07)
    bmi = np.clip(rng.normal(29 + (3 if "diabetes_uncomplicated" in conds else 0), 5.5), 15, 60)
    copd = "chronic_pulmonary_disease" in conds
    vals = dict(
        bmi=bmi, weight=bmi * height ** 2,
        heart_rate=rng.normal(76 + 4 * max(frailty, 0), 10),
        oxygen_saturation=np.clip(rng.normal(97.5 - (3 if copd else 0) - 0.5 * max(frailty, 0), 1.5), 80, 100),
        temperature=rng.normal(36.8, 0.35),
        bp_systolic=rng.normal(118 + 0.4 * max(age - 30, 0), 14),
        bp_diastolic=rng.normal(76, 9),
        respiratory_rate=rng.normal(16 + (2 if copd else 0), 2),
    )
    return [dict(member_id=mid, obs_date=d, vital_name=k, value=round(float(v), 1)) for k, v in vals.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    providers = [f"NPI{1000000000 + i}" for i in range(600)]
    facilities = [f"FAC{i:03d}" for i in range(40)]
    out = {k: [] for k in ["members", "enrollment", "claims_header", "claims_dx", "labs", "vitals"]}
    for i in range(args.members):
        m, e, c, dx, lb, vt = gen_member(rng, f"M{i:07d}", providers, facilities)
        out["members"].append(m); out["enrollment"].append(e)
        out["claims_header"] += c; out["claims_dx"] += dx; out["labs"] += lb; out["vitals"] += vt

    raw = Path(__file__).parent / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(raw / f"{name}.csv", index=False)
        print(f"{name:14s} {len(rows):>9,d} rows")


if __name__ == "__main__":
    main()

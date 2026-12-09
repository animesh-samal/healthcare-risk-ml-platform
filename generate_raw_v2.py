"""Mock RAW data, version 2: the same generator as generate_raw.py plus a post-discharge readmission effect.

Why: in v1 every inpatient stay is an independent Poisson event, so the chance of an admission in the
30 days after a discharge is just the background admission rate (5.7% unplanned), with no early spike
and nothing at discharge that predicts it. Real 30-day readmission runs ~14-20% and depends on what
happened during the stay. v2 keeps all of v1's mechanics and adds:

  After every discharge (a stay that is not a transfer out), an unplanned readmission happens with probability
    sigmoid(READMIT_INTERCEPT + 0.45 frailty + 0.12 n_conditions + 0.06 min(LOS, 14)
            + 0.5 [discharge hemoglobin < 12] + 0.5 [discharge sodium < 135]
            + 0.4 [discharged to SNF] - 0.3 [discharged home with home health]
            + 0.5 [>= 2 other admissions in the prior 365 days] + 0.3 [emergency admission])
  on day 1 + min(29, Geometric(0.09)) after discharge (front-loaded: about a third within 5 days).
  The readmission is emergency (75%) or urgent (25%), shares the index primary diagnosis half the time,
  gets its own discharge labs, and can itself be followed by a readmission (up to 3 in a chain).

The effect runs through quantities the feature pipeline can see (LOS, discharge labs and status, prior
admissions, admit type, conditions), so LACE / HOSPITAL and the models have real signal to find.
Discharge lab values drive the hazard even when the lab is not recorded (10% are not), as in real life.

Outputs go to data/raw_v2/ (v1 in data/raw/ is not touched). Same schema as v1.
Usage: python generate_raw_v2.py [--members 5000] [--seed 42] [--readmit-intercept -4.5]
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from generate_raw import (ACUTE_IP_DX, CONDITION_BASE, DATA_END, DATA_START, ED_ACUTE_DX, INDEX_DATE,
                          PROCEDURE_CODES, gen_vitals, rand_date, sigmoid)
from reference import CHARLSON, GENERIC_OP_DX, ICD_TO_HCC, LABS, NYU_ED_NON_EMERGENT

READMIT_INTERCEPT = -4.5      # tuned so ~15% of eligible discharges have an unplanned 30-day readmission
MAX_CHAIN = 3


def gen_labs(rng, mid, d, age, gender, frailty, conds, p_each=0.9):
    """As generate_raw.gen_labs, but also returns the true values (recorded or not)."""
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
    return out, vals


def gen_member(rng, mid, providers, facilities, readmit_intercept=READMIT_INTERCEPT):
    # ---------------- identical to generate_raw.gen_member up to the inpatient section ----------------
    age = int(np.clip(rng.choice([rng.normal(45, 14), rng.normal(74, 9)], p=[0.55, 0.45]), 18, 98))
    gender = rng.choice(["F", "M"], p=[0.55, 0.45])
    ethnicity = rng.choice(["Not Hispanic or Latino", "Hispanic or Latino", "Unknown"], p=[0.72, 0.2, 0.08])
    frailty = rng.normal(0, 1) + 0.03 * (age - 55)

    conds = {c for c, b in CONDITION_BASE.items() if rng.random() < sigmoid(b + 0.9 * frailty)}
    if "diabetes_uncomplicated" in conds and rng.random() < 0.35:
        conds.add("diabetes_end_organ_damage")
    if "malignancy" in conds and rng.random() < 0.25:
        conds.add("metastatic_solid_tumor")
    if "mild_liver_disease" in conds and rng.random() < 0.25:
        conds.add("moderate_severe_liver_disease")
    if "cerebrovascular_disease" in conds and rng.random() < 0.2:
        conds.add("hemiplegia")

    cond_codes = {}
    for c in conds:
        code = rng.choice(CHARLSON[c][0])
        if c == "diabetes_end_organ_damage":
            cond_codes.pop("diabetes_uncomplicated", None)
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

    for _ in range(rng.poisson(np.exp(1.3 + 0.35 * frailty + 0.12 * n_cond) * span_years)):
        d = rand_date(rng, eff)
        codes = active_codes(d)
        primary = rng.choice(codes) if codes and rng.random() < 0.6 else rng.choice(GENERIC_OP_DX)
        add_claim("OP", d, d, primary, rng.choice(panel), None, rng.lognormal(5.0, 0.7))
        if rng.random() < 0.6:
            vitals.extend(gen_vitals(rng, mid, d, age, gender, frailty, conds))

    for _ in range(rng.poisson(np.exp(-1.1 + 0.5 * frailty + 0.15 * n_cond) * span_years)):
        d = rand_date(rng, eff)
        codes = active_codes(d)
        chronic = [c for c in codes if c in NYU_ED_NON_EMERGENT]
        primary = rng.choice(chronic) if chronic and rng.random() < 0.35 else rng.choice(ED_ACUTE_DX)
        add_claim("ED", d, d, primary, rng.choice(providers), rng.choice(facilities), rng.lognormal(7.0, 0.6))

    # ---------------- inpatient: v1 background stays + v2 post-discharge readmissions ----------------
    base_dates = sorted(rand_date(rng, eff) for _ in range(
        rng.poisson(np.exp(-2.3 + 0.6 * frailty + 0.2 * n_cond) * span_years)))
    admit_dates = list(base_dates)                      # all admissions so far, for the prior-admissions term
    queue = [(d, None, None, 0) for d in base_dates]    # (admit date, forced admit_type, forced primary, chain depth)
    while queue:
        d, forced_type, forced_primary, depth = queue.pop(0)
        los = 1 + rng.poisson(np.exp(0.9 + 0.2 * max(frailty, 0)))
        codes = active_codes(d)
        primary = forced_primary or (rng.choice(codes) if codes and rng.random() < 0.55 else rng.choice(ACUTE_IP_DX))
        p_snf = sigmoid(-2.5 + 0.04 * (age - 65) + 0.5 * frailty)
        status = rng.choice(["01", "06", "03"], p=[(1 - p_snf) * 0.8, (1 - p_snf) * 0.2, p_snf])
        admit_type = forced_type or ("1" if rng.random() < 0.72 else rng.choice(["2", "3"]))
        proc = rng.choice(PROCEDURE_CODES) if rng.random() < (0.55 if admit_type == "3" else 0.25) else None
        fac = rng.choice(facilities)
        transfer = rng.random() < 0.06
        add_claim("IP", d, d + timedelta(days=int(los)), primary, rng.choice(providers), fac,
                  rng.lognormal(9.2 + 0.08 * los, 0.4), admit_type, "02" if transfer else status, proc, 0.9)
        discharge = d + timedelta(days=int(los))
        if transfer:
            los2 = int(1 + rng.poisson(3))
            add_claim("IP", discharge, discharge + timedelta(days=los2), primary, rng.choice(providers),
                      rng.choice(facilities), rng.lognormal(9.0, 0.4), "1", status, None, 0.9)
            discharge += timedelta(days=los2)
            los += los2
        dc_labs, vals = gen_labs(rng, mid, discharge, age, gender, frailty, conds)
        labs.extend(dc_labs)

        # v2: post-discharge readmission hazard
        prior = sum(1 for a in admit_dates if timedelta(0) < d - a <= timedelta(days=365))
        lp = (readmit_intercept + 0.45 * frailty + 0.12 * n_cond + 0.06 * min(los, 14)
              + 0.5 * (vals["hemoglobin"] < 12) + 0.5 * (vals["sodium"] < 135)
              + 0.4 * (status == "03") - 0.3 * (status == "06")
              + 0.5 * (prior >= 2) + 0.3 * (admit_type == "1"))
        if depth < MAX_CHAIN and rng.random() < sigmoid(lp):
            gap = 1 + min(29, int(rng.geometric(0.09)))
            rd = discharge + timedelta(days=gap)
            if rd <= DATA_END:
                admit_dates.append(rd)
                queue.append((rd, "1" if rng.random() < 0.75 else "2",
                              primary if rng.random() < 0.5 else None, depth + 1))

    if rng.random() < sigmoid(0.6 + 0.6 * frailty):
        for _ in range(1 + rng.poisson(1.5)):
            labs.extend(gen_labs(rng, mid, rand_date(rng, eff), age, gender, frailty, conds, p_each=0.6)[0])

    return member, enrollment, claims, dxs, labs, vitals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--readmit-intercept", type=float, default=READMIT_INTERCEPT)
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "raw_v2"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    providers = [f"NPI{1000000000 + i}" for i in range(600)]
    facilities = [f"FAC{i:03d}" for i in range(40)]
    out = {k: [] for k in ["members", "enrollment", "claims_header", "claims_dx", "labs", "vitals"]}
    for i in range(args.members):
        m, e, c, dx, lb, vt = gen_member(rng, f"M{i:07d}", providers, facilities, args.readmit_intercept)
        out["members"].append(m); out["enrollment"].append(e)
        out["claims_header"] += c; out["claims_dx"] += dx; out["labs"] += lb; out["vitals"] += vt

    raw = Path(args.out)
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(raw / f"{name}.csv", index=False)
        print(f"{name:14s} {len(rows):>9,d} rows")


if __name__ == "__main__":
    main()

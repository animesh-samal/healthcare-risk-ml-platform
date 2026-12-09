# Healthcare mock data: raw tables → member feature table

Synthetic, PHI-free data for practising readmission / ED / cost / HCC-gap modelling.
5,000 members, ~62k claims, lab and vital results, and a 101-column feature table.

```
generate_raw.py     -> data/raw/*.csv            (source-system style tables)
build_features.py   -> data/features/member_features.{csv,parquet}, labels.csv
reference.py        code sets: Charlson ICD-10 map, CMS-HCC map + weights, NYU ED probabilities, LOINC
```

Run:
```bash
python3 -m venv .venv && .venv/bin/pip install pandas numpy pyarrow
.venv/bin/python generate_raw.py --members 5000 --seed 42
.venv/bin/python build_features.py
```

**Timeline:** data 2024-07-01 → 2026-09-30. **Index (prediction) date = 2026-07-01.**
Features only use service dates before the index date. Labels use the 90 days after it.
"6mo" = 2026-01-01 → index, "12mo" = 2025-07-01 → index, "60d/90d/180d" = calendar days.

---

## 1. Ideal raw data format (what these features are derived from)

In a real payer/provider the sources are EDI claims (837I/837P institutional/professional claims, 835 remittance),
the 834 enrollment file, CMS risk-score files, and EHR feeds (HL7 v2 ORU for labs, FHIR Observation for vitals).
These are usually landed in a normalized model, either **OMOP CDM** or **FHIR**, or a claims data warehouse like the one below
(Databricks bronze → silver Delta tables):

| Table | Grain | Key columns | Real-world source |
|---|---|---|---|
| `members` | 1 row / member | member_id, birth_date, gender, ethnicity, zip3 | 834 enrollment / MPI |
| `enrollment` | 1 row / eligibility span | member_id, eff_date, term_date, plan_type, prospective_risk_score | 834 + CMS MMR / RAPS risk-score file |
| `claims_header` | 1 row / claim | claim_id, member_id, claim_type (IP/ED/OP), service_from, service_to, admit_type (UB-04 FL14: 1 emergency, 2 urgent, 3 elective), discharge_status (UB-04 FL17: 01 home, 06 home health, 03 SNF, 02 transfer), rendering_provider_id (NPI), facility_id, procedure_code (ICD-10-PCS), allowed_amt, paid_amt | 837I/837P + 835 |
| `claims_dx` | 1 row / claim × diagnosis | claim_id, dx_seq (1 = primary), icd10 | 837 HI segment |
| `labs` | 1 row / result | member_id, result_date, loinc, lab_name, value, unit | HL7 ORU / lab vendor feed / FHIR Observation |
| `vitals` | 1 row / measurement | member_id, obs_date, vital_name, value | EHR flowsheets / FHIR Observation |
| reference tables | code sets | ICD-10 → Charlson, ICD-10 → HCC + coefficients, ED dx → NYU probabilities | Quan 2005, CMS-HCC model software, NYU Wagner |

Simplifications in the mock data: claim lines, revenue codes, CPT/HCPCS, pharmacy claims and claim adjustments/reversals are not modelled.
A real pipeline must dedupe adjusted claims, keep only final versions, and classify ED visits by revenue code 045x / POS 23
rather than a ready-made `claim_type`.

---

## 2. How each feature is derived

### Demographics
| Feature | Derivation |
|---|---|
| `age` | whole years between birth_date and index date |
| `gender`, `ethnicity` | from `members` |

### Utilization (from `claims_header`)
| Feature | Derivation |
|---|---|
| `ed_visits_60d/90d/180d/6mo/12mo` | count of ED claims in window |
| `total_ed_visits` | ED claims across all history |
| `op_visits_6mo/12mo` | distinct OP service dates in window |
| `ip_admits_6mo/12mo` | count of IP claims (each facility stay counts, including transfers) |
| `ip_episodes_6mo/12mo` | IP claims merged into episodes: a stay starting ≤1 day after the previous discharge is the same episode (transfer) |
| `ip_total_los_6mo/12mo` | Σ (service_to − service_from) over IP claims in window |
| `ip_episode_los_12mo` | LOS of the **index admission** = most recent episode in the last 12 months |
| `prior_admits_12mo` | ip_admits_12mo minus the admits belonging to the index episode |
| `days_since_last_ed` | index − last ED date (NaN if never) |
| `days_since_last_ip_discharge` | index − last discharge date (0 = still inpatient; NaN if never) |
| `last_discharge_to_home` / `_snf` | index episode's final discharge_status in {01, 06} / {03} |
| `unique_providers_6mo/12mo` | distinct rendering NPIs in window |
| `unique_primary_dx_6mo/12mo` | distinct primary (dx_seq = 1) ICD-10 codes in window |

### Cost
| Feature | Derivation |
|---|---|
| `{ed,op,ip,total}_paid_{6mo,12mo}` | Σ paid_amt by setting in window |
| `total_allowed_6mo/12mo` | Σ allowed_amt (contracted price; paid = allowed − member cost share − denials) |
| `avg_ed_visit_cost` | ed_paid_12mo / ed_visits_12mo |

### Comorbidity: Charlson (Quan ICD-10 algorithm, 12-month lookback, any diagnosis position)
| Feature | Derivation |
|---|---|
| `has_<condition>` × 17 | 1 if any claim diagnosis maps to the condition |
| `charlson_raw_score` | Σ Charlson weights (1/2/3/6), applying hierarchies: severe liver > mild liver, diabetes with end-organ damage > uncomplicated, metastatic > malignancy |
| `charlson_capped` | LACE "C" component: score, with ≥4 → 5 |
| `condition_count` | number of `has_*` flags = 1 |

### Risk adjustment: CMS-HCC
| Feature | Derivation |
|---|---|
| `claims_hcc_count` | number of HCCs coded in 12 months after HCC hierarchies (e.g. HCC8 metastatic drops HCC11/12) |
| `claims_hcc_weight` | Σ HCC coefficients |
| `claims_hcc_new_6mo` | HCCs coded in the last 6 months but not in months 7–12 (new diagnoses / newly captured conditions) |
| `hcc_risk_score` | recomputed RAF = demographic factor (age/sex) + claims_hcc_weight |
| `enrollment_hcc_risk_score` | CMS-supplied prospective score from the enrollment file (prior year's diagnoses). The gap between this and `hcc_risk_score` signals coding changes. |

### Avoidable ED (NYU ED algorithm)
| Feature | Derivation |
|---|---|
| `avg_prob_non_emergent` | mean over 12-month ED visits of P(non-emergent or primary-care treatable \| primary dx) |
| `has_non_emergent_ed` | any 12-month ED visit with probability ≥ 0.5 |

### Labs and vitals (most recent value in the 12 months before index)
| Feature | Abnormal rule |
|---|---|
| `lab_a1c_value` | ≥ 6.5 % |
| `lab_egfr_value` | < 60 |
| `lab_bun_value` | > 20 mg/dL |
| `lab_creatinine_value` | > 1.3 mg/dL |
| `lab_hemoglobin_value` | < 12 g/dL |
| `lab_albumin_value` | < 3.5 g/dL |
| `lab_sodium_value` | < 135 or > 145 mmol/L |

`lab_*_abnormal` = 0 when no result exists, so read it together with whether the value is null.
`vital_*` holds the most recent bmi, weight, heart_rate, oxygen_saturation, temperature, bp_systolic, bp_diastolic and respiratory_rate.

### LACE readmission index (index = most recent IP episode; components are 0 when there is none)
| Feature | Derivation |
|---|---|
| `l_score` | LOS: 0d→0, 1→1, 2→2, 3→3, 4–6→4, 7–13→5, ≥14→7 |
| `a_score` | 3 if emergent admission (admit_type = 1) |
| `charlson_capped` | Charlson component (see above) |
| `c_hcc_score` | **custom variant:** HCC count with ≥4 → 5, replacing Charlson |
| `e_score` | ED visits in the 6 months before index, capped at 4 |
| `lace_total` | L + A + charlson_capped + E |
| `lace_c_hcc_total` | L + A + c_hcc_score + E |

### HOSPITAL score (measured at the index discharge)
| Feature | Derivation |
|---|---|
| `h_score` | hemoglobin < 12 in the 7 days before discharge → 1 |
| `o_score` | oncology discharge (primary dx is C-code) → 2 |
| `s_score` | sodium < 135 at discharge → 1 |
| `p_score` | procedure during the stay → 1 |
| `i_score` | index admission type urgent/emergent → 1 |
| `t_score` | admissions in prior 12 months: 0–1→0, 2–5→2, >5→5 |
| `a_los_score` | LOS ≥ 5 days → 2 |
| `hospital_total` | sum of the above |

> The column names in the original list are ambiguous, because LACE "A" and HOSPITAL "A" collide.
> The mapping above for `i_score` / `t_score` / `a_los_score` is our convention. Confirm it with the source team if real data arrives.

### Labels (`labels.csv`, not features)
`ip_admit_next_90d` (~5%), `ed_visit_next_90d` (~12%), `total_paid_next_90d`.

---

## 3. Mock-data caveats
- A hidden per-member frailty variable drives conditions, utilization, cost and labs, so correlations are realistic in direction but cleaner than real data.
- About 57% of members have no labs and about 12% have no vitals. Missingness depends on utilization (informative missingness), as in real data.
- HCC coefficients are approximate V24 values. Charlson and NYU mappings are small, representative code subsets.

"""Code sets used by the Databricks feature pipeline.

Copied from ../../reference.py (the pandas pipeline's source of truth) with one change: the lab abnormal rules
are thresholds instead of lambdas, so they can be stored in a Delta reference table.
tests/test_parity.py checks that this file still matches reference.py.
"""

# Charlson condition -> (ICD-10 codes used in mock claims, Charlson weight)
CHARLSON = {
    "myocardial_infarction":         (["I21.4", "I22.0", "I25.2"], 1),
    "congestive_heart_failure":      (["I50.22", "I50.32", "I11.0"], 1),
    "peripheral_vascular_disease":   (["I70.213", "I73.9", "I71.4"], 1),
    "cerebrovascular_disease":       (["I63.9", "G45.9", "I69.354"], 1),
    "dementia":                      (["F03.90", "G30.1", "F01.50"], 1),
    "chronic_pulmonary_disease":     (["J44.1", "J44.9", "J45.40"], 1),
    "rheumatic_disease":             (["M05.79", "M06.9", "M32.14"], 1),
    "peptic_ulcer_disease":          (["K25.9", "K26.9", "K27.9"], 1),
    "mild_liver_disease":            (["K70.30", "K73.9", "K76.0"], 1),
    "diabetes_uncomplicated":        (["E11.9", "E10.9", "E11.65"], 1),
    "diabetes_end_organ_damage":     (["E11.22", "E11.40", "E11.319"], 2),
    "hemiplegia":                    (["G81.94", "G81.91", "G82.20"], 2),
    "renal_disease":                 (["N18.4", "N18.5", "N18.6"], 2),
    "malignancy":                    (["C50.911", "C18.9", "C61"], 2),
    "moderate_severe_liver_disease": (["K72.10", "I85.00", "K76.6"], 3),
    "metastatic_solid_tumor":        (["C78.00", "C79.51", "C78.7"], 6),
    "aids_hiv":                      (["B20"], 6),
}

# Charlson hierarchies: if the key condition is present, the value condition scores 0
CHARLSON_HIERARCHY = {
    "moderate_severe_liver_disease": "mild_liver_disease",
    "diabetes_end_organ_damage": "diabetes_uncomplicated",
    "metastatic_solid_tumor": "malignancy",
}

# ICD-10 -> (HCC, approx CMS-HCC V24 community non-dual aged coefficient)
ICD_TO_HCC = {
    "C78.00": ("HCC8", 2.659), "C79.51": ("HCC8", 2.659), "C78.7": ("HCC8", 2.659),
    "C18.9": ("HCC11", 0.307), "C50.911": ("HCC12", 0.150), "C61": ("HCC12", 0.150),
    "E11.22": ("HCC18", 0.302), "E11.40": ("HCC18", 0.302), "E11.319": ("HCC18", 0.302),
    "E11.9": ("HCC19", 0.105), "E10.9": ("HCC19", 0.105), "E11.65": ("HCC18", 0.302),
    "K72.10": ("HCC27", 0.882), "I85.00": ("HCC27", 0.882), "K76.6": ("HCC27", 0.882),
    "K70.30": ("HCC28", 0.363), "K73.9": ("HCC29", 0.147),
    "M05.79": ("HCC40", 0.421), "M06.9": ("HCC40", 0.421), "M32.14": ("HCC40", 0.421),
    "F03.90": ("HCC52", 0.346), "G30.1": ("HCC52", 0.346), "F01.50": ("HCC51", 0.346),
    "G81.94": ("HCC103", 0.437), "G81.91": ("HCC103", 0.437), "G82.20": ("HCC72", 0.481),
    "I50.22": ("HCC85", 0.331), "I50.32": ("HCC85", 0.331), "I11.0": ("HCC85", 0.331),
    "I21.4": ("HCC86", 0.195), "I22.0": ("HCC86", 0.195),
    "I63.9": ("HCC100", 0.230), "I69.354": ("HCC103", 0.437),
    "I70.213": ("HCC108", 0.288), "I73.9": ("HCC108", 0.288), "I71.4": ("HCC108", 0.288),
    "J44.1": ("HCC111", 0.335), "J44.9": ("HCC111", 0.335), "J45.40": ("HCC111", 0.335),
    "N18.4": ("HCC137", 0.289), "N18.5": ("HCC136", 0.289), "N18.6": ("HCC136", 0.289),
    "B20": ("HCC1", 0.344),
}

# HCC hierarchies: higher-severity HCC drops the listed lower ones
HCC_HIERARCHY = {
    "HCC8": ["HCC11", "HCC12"],
    "HCC11": ["HCC12"],
    "HCC18": ["HCC19"],
    "HCC27": ["HCC28", "HCC29"],
    "HCC28": ["HCC29"],
    "HCC136": ["HCC137"],
    "HCC51": ["HCC52"],
}

# ED primary dx -> NYU algorithm probability that the visit was non-emergent
# (sum of "non-emergent" + "emergent, primary-care treatable" buckets)
NYU_ED_NON_EMERGENT = {
    "J06.9": 0.85,   # acute URI
    "N39.0": 0.70,   # UTI
    "R10.9": 0.55,   # abdominal pain
    "M54.50": 0.80,  # low back pain
    "K52.9": 0.65,   # gastroenteritis
    "R51.9": 0.60,   # headache
    "S93.401A": 0.20,  # ankle sprain (injury)
    "S52.501A": 0.05,  # radius fracture
    "R07.9": 0.25,   # chest pain
    "R06.02": 0.30,  # shortness of breath
    "I50.22": 0.10, "J44.1": 0.15, "I63.9": 0.02, "I21.4": 0.01,
    "E11.65": 0.35, "N18.5": 0.10, "F03.90": 0.30,
}

GENERIC_OP_DX = ["Z00.00", "I10", "E78.5", "Z23", "M25.561", "R53.83", "Z79.4"]
ONCOLOGY_DX_PREFIX = ("C",)

# Lab LOINC codes and abnormal rules (applied to the most recent result in the window).
# Databricks port: the lambdas in reference.py become data so they can live in a Delta reference table.
# (loinc, unit, abnormal_below, abnormal_above, above_inclusive): abnormal if value < abnormal_below,
# or value > abnormal_above (>= when above_inclusive).
LABS = {
    "a1c":        ("4548-4",  "%",             None, 6.5,  True),
    "egfr":       ("33914-3", "mL/min/1.73m2", 60,   None, False),
    "bun":        ("3094-0",  "mg/dL",         None, 20,   False),
    "creatinine": ("2160-0",  "mg/dL",         None, 1.3,  False),
    "hemoglobin": ("718-7",   "g/dL",          12,   None, False),
    "albumin":    ("1751-7",  "g/dL",          3.5,  None, False),
    "sodium":     ("2951-2",  "mmol/L",        135,  145,  False),
}

VITALS = ["bmi", "heart_rate", "oxygen_saturation", "temperature",
          "bp_systolic", "bp_diastolic", "weight", "respiratory_rate"]

# UB-04 discharge status codes
DISCHARGE_HOME = {"01", "06"}   # home / home health
DISCHARGE_SNF = {"03"}

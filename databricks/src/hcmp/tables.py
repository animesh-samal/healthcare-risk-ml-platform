"""Unity Catalog names and typed schemas for the bronze / silver / gold layers.

Layout (catalog defaults to `healthcare_ml`, overridable per bundle target):

    <catalog>.landing   volume `raw_files`   CSV drops from the source systems (834/837/835/HL7/FHIR extracts)
    <catalog>.bronze    one Delta table per source file, all columns as strings + lineage columns
    <catalog>.silver    typed, de-duplicated, validated tables (same names as bronze)
    <catalog>.ref       code sets (Charlson, HCC, NYU ED, lab rules, discharge codes)
    <catalog>.gold      member_features (Feature Store table), member_labels, member_risk_scores
    <catalog>.care_mgmt registered MLflow models (shared with ../mlops/config.py)

ASSUMPTION: the catalog name `healthcare_ml` and model schema `care_mgmt` follow ../mlops/config.py so that the
Databricks job and the MLOps code register into the same place.
"""
from pyspark.sql.types import (DateType, DoubleType, IntegerType, StringType, StructField, StructType)

DEFAULT_CATALOG = "healthcare_ml"
RAW_VOLUME = "raw_files"            # /Volumes/<catalog>/landing/raw_files/<table>/*.csv
SOURCES = ["members", "enrollment", "claims_header", "claims_dx", "labs", "vitals"]


def fq(catalog: str, schema: str, table: str) -> str:
    return f"{catalog}.{schema}.{table}"


def volume_path(catalog: str, table: str | None = None) -> str:
    base = f"/Volumes/{catalog}/landing/{RAW_VOLUME}"
    return f"{base}/{table}" if table else base


S, D, F, I = StringType(), DateType(), DoubleType(), IntegerType()

# Silver schemas. Natural keys drive de-duplication in the silver notebook.
SILVER = {
    "members": (StructType([StructField("member_id", S, False), StructField("birth_date", D),
                            StructField("gender", S), StructField("ethnicity", S), StructField("zip3", S)]),
                ["member_id"]),
    "enrollment": (StructType([StructField("member_id", S, False), StructField("eff_date", D),
                               StructField("term_date", D), StructField("plan_type", S),
                               StructField("prospective_risk_score", F)]),
                   ["member_id", "eff_date"]),
    "claims_header": (StructType([StructField("claim_id", S, False), StructField("member_id", S, False),
                                  StructField("claim_type", S), StructField("service_from", D),
                                  StructField("service_to", D), StructField("admit_type", S),
                                  StructField("discharge_status", S), StructField("rendering_provider_id", S),
                                  StructField("facility_id", S), StructField("procedure_code", S),
                                  StructField("allowed_amt", F), StructField("paid_amt", F)]),
                      ["claim_id"]),
    "claims_dx": (StructType([StructField("claim_id", S, False), StructField("dx_seq", I),
                              StructField("icd10", S)]),
                  ["claim_id", "dx_seq"]),
    # Labs/vitals have no natural key: the same member can have two results for one test on one day.
    # Silver keeps every row and carries `_row_id` (ingest order) as the tie-breaker for "most recent".
    "labs": (StructType([StructField("member_id", S, False), StructField("result_date", D),
                         StructField("loinc", S), StructField("lab_name", S), StructField("value", F),
                         StructField("unit", S)]),
             None),
    "vitals": (StructType([StructField("member_id", S, False), StructField("obs_date", D),
                           StructField("vital_name", S), StructField("value", F)]),
               None),
}

# Columns that must not be null in silver (rows failing these go to silver.<table>_quarantine).
REQUIRED = {
    "members": ["member_id", "birth_date"],
    "enrollment": ["member_id", "eff_date"],
    "claims_header": ["claim_id", "member_id", "claim_type", "service_from", "service_to"],
    "claims_dx": ["claim_id", "dx_seq", "icd10"],
    "labs": ["member_id", "result_date", "lab_name"],
    "vitals": ["member_id", "obs_date", "vital_name"],
}

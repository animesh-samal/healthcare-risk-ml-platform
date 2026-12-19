"""PySpark port of ../../build_features.py.

`build_member_features(tables, index_date)` returns one row per member enrolled on the index date, with the same 101 feature columns as
data/features/member_features.csv, plus `member_id` and `index_date` (the Feature Store primary key).
`build_labels(tables, index_date)` returns the three 90-day outcome labels.

Unlike the pandas version, the index date is a parameter, so the same code builds the monthly snapshots the
models thread trains on (see `build_snapshots`). Every feature only uses service dates before the index date;
labels use [index_date, index_date + horizon).

`tables` is a dict of silver DataFrames keyed by source name (see tables.SILVER for the schemas). Labs and vitals
may carry a `_row_id` column (ingest order) used to break ties between results on the same day.
"""
from __future__ import annotations

from functools import reduce

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from . import reference_data as R

FEATURE_COLUMNS = """claims_hcc_weight age days_since_last_ed op_paid_6mo charlson_raw_score enrollment_hcc_risk_score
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

KEY_COLUMNS = ["member_id", "index_date"]
LABEL_COLUMNS = ["ip_admit_next_90d", "ed_visit_next_90d", "total_paid_next_90d"]

# Not zero-filled when unobserved (same rule as build_features.py).
KEEP_NULL = ({"days_since_last_ed", "days_since_last_ip_discharge", "avg_prob_non_emergent", "ip_episode_los_12mo",
              "enrollment_hcc_risk_score", "avg_ed_visit_cost"}
             | {c for c in FEATURE_COLUMNS if c.startswith(("lab_", "vital_")) and not c.endswith("_abnormal")})
STRING_COLUMNS = {"gender", "ethnicity"}
DOUBLE_COLUMNS = ({c for c in FEATURE_COLUMNS if "paid" in c or "allowed" in c}
                  | {"claims_hcc_weight", "hcc_risk_score", "enrollment_hcc_risk_score", "avg_prob_non_emergent",
                     "avg_ed_visit_cost"}
                  | {c for c in KEEP_NULL if c.startswith(("lab_", "vital_"))})


# ----------------------------------------------------------------------------------------------------------------
# Reference tables
# ----------------------------------------------------------------------------------------------------------------
def reference_tables(spark: SparkSession) -> dict[str, DataFrame]:
    """Code sets as small DataFrames. The ref notebook persists these to <catalog>.ref.*."""
    charlson = [(code, cond, w) for cond, (codes, w) in R.CHARLSON.items() for code in codes]
    hcc = [(code, h, float(w)) for code, (h, w) in R.ICD_TO_HCC.items()]
    labs = [(n, l, u, None if lo is None else float(lo), None if hi is None else float(hi), inc)
            for n, (l, u, lo, hi, inc) in R.LABS.items()]
    return {
        "charlson_map": spark.createDataFrame(charlson, "icd10 string, condition string, weight int"),
        "charlson_hierarchy": spark.createDataFrame(list(R.CHARLSON_HIERARCHY.items()),
                                                    "parent_condition string, child_condition string"),
        "hcc_map": spark.createDataFrame(hcc, "icd10 string, hcc string, coefficient double"),
        "hcc_hierarchy": spark.createDataFrame([(p, c) for p, cs in R.HCC_HIERARCHY.items() for c in cs],
                                               "parent_hcc string, child_hcc string"),
        "nyu_ed": spark.createDataFrame(list(R.NYU_ED_NON_EMERGENT.items()), "icd10 string, p_non_emergent double"),
        "lab_rules": spark.createDataFrame(labs, "lab_name string, loinc string, unit string, abnormal_below double, "
                                                 "abnormal_above double, above_inclusive boolean"),
        "discharge_status": spark.createDataFrame(
            [(c, "home") for c in sorted(R.DISCHARGE_HOME)] + [(c, "snf") for c in sorted(R.DISCHARGE_SNF)],
            "discharge_status string, discharge_group string"),
    }


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------
def _n(cond):
    """Count rows where cond holds."""
    return F.sum(F.when(cond, 1).otherwise(0))


def _bucket(x, edges, scores):
    """scores[i] for the first edge with x <= edges[i], else scores[-1] (mirrors bucket() in build_features.py)."""
    expr = F.lit(scores[-1])
    for e, s in reversed(list(zip(edges, scores[:-1]))):
        expr = F.when(x <= e, s).otherwise(expr)
    return expr


def _latest_by_name(df, date_col, name_col, names, prefix, start, end, suffix=""):
    """Most recent value per member and test in [start, end); ties on the same day go to the last ingested row."""
    order = F.struct(F.col(date_col), F.col("_row_id")) if "_row_id" in df.columns else F.col(date_col)
    w = df.filter((F.col(date_col) < end) & (F.col(date_col) >= start) & F.col("value").isNotNull())
    last = w.groupBy("member_id", name_col).agg(F.max_by("value", order).alias("value"))
    wide = last.groupBy("member_id").pivot(name_col, names).agg(F.first("value"))
    return wide.select("member_id", *[F.col(n).cast("double").alias(f"{prefix}{n}{suffix}") for n in names])


def _apply_hcc_hierarchy(arr_col):
    """Drop an HCC when any of its parents is in the same set (equivalent to hcc_set() in build_features.py)."""
    parents_of: dict[str, list[str]] = {}
    for p, cs in R.HCC_HIERARCHY.items():
        for c in cs:
            parents_of.setdefault(c, []).append(p)

    def dropped(h):
        conds = [(h == c) & reduce(lambda a, b: a | b, [F.array_contains(arr_col, p) for p in ps])
                 for c, ps in parents_of.items()]
        return reduce(lambda a, b: a | b, conds)

    return F.filter(arr_col, lambda h: ~dropped(h))


# ----------------------------------------------------------------------------------------------------------------
# Inpatient episodes
# ----------------------------------------------------------------------------------------------------------------
def ip_episodes(ip: DataFrame) -> DataFrame:
    """Merge IP claims into episodes: a stay starting <= 1 day after the previous claim's discharge is a transfer."""
    w = Window.partitionBy("member_id").orderBy("service_from", "claim_id")
    ip = (ip.withColumn("rn", F.row_number().over(w))
            .withColumn("prev_end", F.lag("service_to").over(w))
            .withColumn("new_ep", (F.col("prev_end").isNull()
                                   | (F.col("service_from") > F.date_add("prev_end", 1))).cast("int"))
            .withColumn("episode_no", F.sum("new_ep").over(w.rowsBetween(Window.unboundedPreceding, 0))))
    ep = ip.groupBy("member_id", "episode_no").agg(
        F.min("service_from").alias("start"),
        F.max("service_to").alias("end"),
        F.count("*").alias("n_claims"),
        # first / last non-null value in claim order (pandas groupby first/last skip nulls)
        F.min_by("admit_type", F.when(F.col("admit_type").isNotNull(), F.col("rn"))).alias("admit_type"),
        F.max_by("discharge_status", F.when(F.col("discharge_status").isNotNull(), F.col("rn")))
         .alias("discharge_status"),
        F.max(F.col("procedure_code").isNotNull().cast("int")).alias("has_proc"),
        F.min_by("claim_id", "rn").alias("first_claim"))
    return ep.withColumn("los", F.datediff("end", "start"))


# ----------------------------------------------------------------------------------------------------------------
# Cohort
# ----------------------------------------------------------------------------------------------------------------
def enrolled_members(t: dict[str, DataFrame], index_date: str) -> DataFrame:
    """Members with an enrollment span covering the index date (eff_date <= index < term_date, open-ended if null).

    Decision (2026-12-03): snapshots include only members enrolled on their index date. The pandas build used every
    member; on 2026-07-01 everyone is enrolled, so parity is unaffected.
    """
    idx = F.to_date(F.lit(index_date))
    live = t["enrollment"].filter((F.col("eff_date") <= idx)
                                  & (F.col("term_date").isNull() | (F.col("term_date") > idx)))
    return t["members"].join(live.select("member_id").distinct(), "member_id", "left_semi")


# ----------------------------------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------------------------------
def build_member_features(t: dict[str, DataFrame], index_date: str, ref: dict[str, DataFrame] | None = None,
                          members: DataFrame | None = None) -> DataFrame:
    """One row per enrolled member as of `index_date` (yyyy-MM-dd). `members` overrides the cohort."""
    spark = t["claims_header"].sparkSession
    ref = ref or reference_tables(spark)
    idx = F.to_date(F.lit(index_date))
    d6, d12 = F.add_months(idx, -6), F.add_months(idx, -12)

    m = (members if members is not None else enrolled_members(t, index_date)).select(
        "member_id", "birth_date", "gender", "ethnicity")
    ch = t["claims_header"]
    # A stay still open on the index date: count only the days before it, and its discharge is not known yet.
    open_stay = F.col("service_to") >= idx
    pre = (ch.filter(F.col("service_from") < idx)
           .withColumn("discharge_status", F.when(open_stay, F.lit(None).cast("string")).otherwise(F.col("discharge_status")))
           .withColumn("service_to", F.when(open_stay, idx).otherwise(F.col("service_to"))))
    sf = F.col("service_from")
    is_ed, is_op, is_ip = (F.col("claim_type") == k for k in ("ED", "OP", "IP"))
    windows = {"6mo": d6, "12mo": d12}

    # --- demographics + enrollment risk score (latest span starting on/before the index date) ---
    base = m.select("member_id", "gender", "ethnicity",
                    F.floor(F.datediff(idx, "birth_date") / 365.25).cast("int").alias("age"))
    enr = (t["enrollment"].filter(F.col("eff_date") <= idx).groupBy("member_id")
           .agg(F.max_by("prospective_risk_score", "eff_date").alias("enrollment_hcc_risk_score")))

    # --- utilisation counts and cost by setting ---
    aggs = [_n(is_ed & (sf >= F.date_sub(idx, d))).alias(f"ed_visits_{d}d") for d in (60, 90, 180)]
    for lbl, since in windows.items():
        inw = sf >= since
        aggs += [
            _n(is_ed & inw).alias(f"ed_visits_{lbl}"),
            F.countDistinct(F.when(is_op & inw, sf)).alias(f"op_visits_{lbl}"),
            _n(is_ip & inw).alias(f"ip_admits_{lbl}"),
            F.sum(F.when(is_ed & inw, F.col("paid_amt"))).alias(f"ed_paid_{lbl}"),
            F.sum(F.when(is_op & inw, F.col("paid_amt"))).alias(f"op_paid_{lbl}"),
            F.sum(F.when(is_ip & inw, F.col("paid_amt"))).alias(f"ip_paid_{lbl}"),
            F.sum(F.when(inw, F.col("paid_amt"))).alias(f"total_paid_{lbl}"),
            F.sum(F.when(inw, F.col("allowed_amt"))).alias(f"total_allowed_{lbl}"),
            F.countDistinct(F.when(inw, F.col("rendering_provider_id"))).alias(f"unique_providers_{lbl}"),
            F.sum(F.when(is_ip & inw, F.datediff("service_to", "service_from"))).alias(f"ip_total_los_{lbl}"),
        ]
    aggs += [_n(is_ed).alias("total_ed_visits"),
             F.datediff(idx, F.max(F.when(is_ed, sf))).alias("days_since_last_ed")]
    util = pre.groupBy("member_id").agg(*aggs)

    # --- diagnoses dated by their claim ---
    dx = t["claims_dx"].join(ch.select("claim_id", "member_id", "service_from", "claim_type"), "claim_id")
    dxp = dx.filter(F.col("service_from") < idx)
    dx12 = dxp.filter(F.col("service_from") >= d12)
    prim = dxp.filter(F.col("dx_seq") == 1).groupBy("member_id").agg(
        *[F.countDistinct(F.when(sf >= since, F.col("icd10"))).alias(f"unique_primary_dx_{lbl}")
          for lbl, since in windows.items()])

    # --- avoidable ED (NYU algorithm) over 12-month ED visits' primary dx ---
    nyu = (dx12.filter((F.col("claim_type") == "ED") & (F.col("dx_seq") == 1))
           .join(ref["nyu_ed"], "icd10", "left").groupBy("member_id")
           .agg(F.avg("p_non_emergent").alias("avg_prob_non_emergent"),
                F.max((F.col("p_non_emergent") >= 0.5).cast("int")).alias("has_non_emergent_ed")))

    # --- inpatient episodes; index admission = most recent episode starting in the last 12 months ---
    ep = ip_episodes(pre.filter(is_ip))
    ep_aggs = ep.groupBy("member_id").agg(
        *[_n(F.col("start") >= since).alias(f"ip_episodes_{lbl}") for lbl, since in windows.items()],
        F.greatest(F.datediff(idx, F.max("end")), F.lit(0)).alias("days_since_last_ip_discharge"))
    idx_ep = (ep.filter(F.col("start") >= d12)
              .withColumn("_r", F.row_number().over(Window.partitionBy("member_id").orderBy(F.desc("start"))))
              .filter("_r = 1").drop("_r"))
    groups = {r["discharge_status"]: r["discharge_group"] for r in ref["discharge_status"].collect()}
    home = [k for k, v in groups.items() if v == "home"]
    snf = [k for k, v in groups.items() if v == "snf"]
    prim_dx = t["claims_dx"].filter(F.col("dx_seq") == 1).select(F.col("claim_id").alias("first_claim"),
                                                                 F.col("icd10").alias("idx_primary_dx"))
    idx_ep = idx_ep.join(prim_dx, "first_claim", "left").select(
        "member_id", F.lit(1).alias("has_idx"), F.col("end").alias("idx_end"),
        F.col("los").alias("ip_episode_los_12mo"), F.col("n_claims").alias("idx_n_claims"),
        F.col("discharge_status").isin(home).cast("int").alias("last_discharge_to_home"),
        F.col("discharge_status").isin(snf).cast("int").alias("last_discharge_to_snf"),
        F.when(F.col("admit_type") == "1", 3).otherwise(0).alias("a_score"),
        F.col("admit_type").isin("1", "2").cast("int").alias("i_score"),
        F.col("has_proc").alias("p_score"),
        F.when(F.col("idx_primary_dx").startswith("C"), 2).otherwise(0).alias("o_score"))

    # --- Charlson (Quan ICD-10; any position; 12-month lookback) with hierarchies ---
    conds = list(R.CHARLSON)
    cset = (dx12.join(ref["charlson_map"], "icd10").groupBy("member_id")
            .agg(F.collect_set("condition").alias("conds")))
    has = {c: F.array_contains("conds", c).cast("int") for c in conds}
    child_of = {child: parent for parent, child in R.CHARLSON_HIERARCHY.items()}
    score = reduce(lambda a, b: a + b,
                   [has[c] * w * ((1 - has[child_of[c]]) if c in child_of else 1)
                    for c, (_, w) in R.CHARLSON.items()])
    charlson = cset.select("member_id", *[has[c].alias(f"has_{c}") for c in conds],
                           score.alias("charlson_raw_score"),
                           reduce(lambda a, b: a + b, has.values()).alias("condition_count"))

    # --- CMS-HCC: sets after hierarchy for 12mo, last 6mo and months 7-12 ---
    hcc_w = F.create_map(*[x for h, w in {h: w for h, w in R.ICD_TO_HCC.values()}.items()
                           for x in (F.lit(h), F.lit(float(w)))])
    hsets = (dx12.join(ref["hcc_map"], "icd10").groupBy("member_id")
             .agg(F.collect_set("hcc").alias("all12"),
                  F.collect_set(F.when(sf >= d6, F.col("hcc"))).alias("recent"),
                  F.collect_set(F.when(sf < d6, F.col("hcc"))).alias("older"))
             .select("member_id", *[_apply_hcc_hierarchy(F.col(c)).alias(c) for c in ("all12", "recent", "older")]))
    hcc = hsets.select(
        "member_id", F.size("all12").alias("claims_hcc_count"),
        F.round(F.aggregate(F.transform("all12", lambda h: hcc_w[h]), F.lit(0.0), lambda a, x: a + x), 3)
         .alias("claims_hcc_weight"),
        F.size(F.array_except("recent", "older")).alias("claims_hcc_new_6mo"))
    # Members with any 12-month dx but no HCC get 0 (pandas builds hcc rows for every member with a dx).

    # --- labs & vitals: most recent value in the 12 months before index ---
    labs = _latest_by_name(t["labs"], "result_date", "lab_name", list(R.LABS), "lab_", d12, idx, "_value")
    vitals = _latest_by_name(t["vitals"], "obs_date", "vital_name", list(R.VITALS), "vital_", d12, idx)

    # --- HOSPITAL lab components: last hemoglobin / sodium in the 7 days up to the index discharge ---
    lab_src = t["labs"].filter(F.col("lab_name").isin("hemoglobin", "sodium") & (F.col("result_date") < idx))
    order = F.struct("result_date", "_row_id") if "_row_id" in lab_src.columns else F.col("result_date")
    dlabs = (lab_src.join(idx_ep.select("member_id", "idx_end"), "member_id")
             .filter((F.col("result_date") <= F.col("idx_end")) & (F.col("result_date") >= F.date_sub("idx_end", 7)))
             .groupBy("member_id", "lab_name").agg(F.max_by("value", order).alias("v"))
             .groupBy("member_id").pivot("lab_name", ["hemoglobin", "sodium"]).agg(F.first("v"))
             .select("member_id", F.coalesce((F.col("hemoglobin") < 12).cast("int"), F.lit(0)).alias("h_score"),
                     F.coalesce((F.col("sodium") < 135).cast("int"), F.lit(0)).alias("s_score")))

    f = base
    for part in (enr, util, prim, nyu, ep_aggs, idx_ep, charlson, hcc, labs, vitals, dlabs):
        f = f.join(part, "member_id", "left")

    # zero-fill counts / costs / flags (everything not in KEEP_NULL)
    fill_cols = [c for c in f.columns if c not in KEEP_NULL and c not in STRING_COLUMNS
                 and c not in ("member_id", "birth_date", "idx_end")]
    f = f.fillna(0, subset=fill_cols)

    # derived columns
    rules = {r["lab_name"]: r for r in ref["lab_rules"].collect()}
    for name in R.LABS:
        r, v = rules[name], F.col(f"lab_{name}_value")
        conds_ = []
        if r["abnormal_below"] is not None:
            conds_.append(v < r["abnormal_below"])
        if r["abnormal_above"] is not None:
            conds_.append(v >= r["abnormal_above"] if r["above_inclusive"] else v > r["abnormal_above"])
        f = f.withColumn(f"lab_{name}_abnormal", F.coalesce(reduce(lambda a, b: a | b, conds_).cast("int"), F.lit(0)))

    demo = 0.25 + 0.006 * F.greatest(F.col("age") - 40, F.lit(0)) + F.when(F.col("gender") == "M", 0.05).otherwise(0)
    los = F.col("ip_episode_los_12mo")
    f = (f.withColumn("hcc_risk_score", F.round(demo + F.col("claims_hcc_weight"), 3))
          .withColumn("avg_ed_visit_cost",
                      F.round(F.col("ed_paid_12mo") / F.when(F.col("ed_visits_12mo") > 0, F.col("ed_visits_12mo")), 2))
          .withColumn("prior_admits_12mo", F.col("ip_admits_12mo") - F.col("idx_n_claims"))
          # LACE
          .withColumn("l_score", F.when(los.isNull(), 0).otherwise(_bucket(los, [0, 1, 2, 3, 6, 13],
                                                                            [0, 1, 2, 3, 4, 5, 7])))
          .withColumn("charlson_capped", F.when(F.col("charlson_raw_score") >= 4, 5).otherwise(F.col("charlson_raw_score")))
          .withColumn("c_hcc_score", F.when(F.col("claims_hcc_count") >= 4, 5).otherwise(F.col("claims_hcc_count")))
          .withColumn("e_score", F.least(F.col("ed_visits_6mo"), F.lit(4)))
          .withColumn("lace_total", F.col("l_score") + F.col("a_score") + F.col("charlson_capped") + F.col("e_score"))
          .withColumn("lace_c_hcc_total", F.col("l_score") + F.col("a_score") + F.col("c_hcc_score") + F.col("e_score"))
          # HOSPITAL
          .withColumn("t_score", F.when(F.col("has_idx") == 1, _bucket(F.col("prior_admits_12mo"), [1, 5], [0, 2, 5]))
                      .otherwise(0))
          .withColumn("a_los_score", F.when(los >= 5, 2).otherwise(0))
          .withColumn("hospital_total", F.col("h_score") + F.col("o_score") + F.col("s_score") + F.col("p_score")
                      + F.col("i_score") + F.col("t_score") + F.col("a_los_score")))

    def typed(c):
        col = F.col(c)
        if c in STRING_COLUMNS:
            return col.alias(c)
        if c in DOUBLE_COLUMNS:
            return F.round(col.cast("double"), 3).alias(c)
        return col.cast("int").alias(c)

    missing = set(FEATURE_COLUMNS) - set(f.columns)
    assert not missing, f"missing columns: {missing}"
    return f.select("member_id", idx.alias("index_date"), *[typed(c) for c in FEATURE_COLUMNS])


def build_labels(t: dict[str, DataFrame], index_date: str, horizon_days: int = 90,
                 members: DataFrame | None = None) -> DataFrame:
    """Outcomes in [index_date, index_date + horizon_days): any IP admit, any ED visit, total paid."""
    idx = F.to_date(F.lit(index_date))
    post = t["claims_header"].filter((F.col("service_from") >= idx)
                                     & (F.col("service_from") < F.date_add(idx, horizon_days)))
    agg = post.groupBy("member_id").agg(
        F.max((F.col("claim_type") == "IP").cast("int")).alias("ip_admit_next_90d"),
        F.max((F.col("claim_type") == "ED").cast("int")).alias("ed_visit_next_90d"),
        F.round(F.sum("paid_amt"), 2).alias("total_paid_next_90d"))
    m = (members if members is not None else enrolled_members(t, index_date)).select("member_id")
    return (m.join(agg, "member_id", "left").fillna(0, subset=LABEL_COLUMNS)
            .select("member_id", idx.alias("index_date"), *LABEL_COLUMNS))


def build_snapshots(t: dict[str, DataFrame], index_dates: list[str], with_labels: bool = True):
    """Union of feature (and label) snapshots for several index dates, e.g. the monthly training cohort."""
    ref = reference_tables(t["claims_header"].sparkSession)
    feats = reduce(DataFrame.unionByName, [build_member_features(t, d, ref) for d in index_dates])
    if not with_labels:
        return feats
    labels = reduce(DataFrame.unionByName, [build_labels(t, d) for d in index_dates])
    return feats, labels

-- Databricks SQL: serving views over the gold layer. Run as a SQL task in the job (see resources/) or in a SQL editor.
-- ${catalog} is a job parameter (defaults to healthcare_ml).

USE CATALOG IDENTIFIER(:catalog);

-- Care-manager worklist: latest scoring date, one row per member, with the drivers a care manager reads first.
CREATE OR REPLACE VIEW gold.v_care_mgmt_worklist AS
WITH latest AS (SELECT max(index_date) AS d FROM gold.member_risk_scores),
s AS (
  SELECT member_id, index_date,
         max(CASE WHEN target = 'ip_admit_90d' THEN score END)        AS ip_admit_90d_risk,
         max(CASE WHEN target = 'ip_admit_90d' THEN score_pctile END) AS ip_admit_90d_pctile,
         max(CASE WHEN target = 'ed_visit_90d' THEN score END)        AS ed_visit_90d_risk,
         max(CASE WHEN target = 'cost_90d' THEN score END)      AS cost_90d_pred
  FROM gold.member_risk_scores
  WHERE index_date = (SELECT d FROM latest)
  GROUP BY member_id, index_date)
SELECT s.*, f.age, f.gender, f.lace_total, f.hospital_total, f.charlson_raw_score, f.hcc_risk_score,
       f.ip_admits_12mo, f.ed_visits_6mo, f.days_since_last_ip_discharge, f.total_paid_12mo,
       f.lab_a1c_abnormal, f.lab_egfr_abnormal, f.has_congestive_heart_failure, f.has_chronic_pulmonary_disease,
       dense_rank() OVER (ORDER BY s.ip_admit_90d_risk DESC) AS outreach_rank
FROM s JOIN gold.member_features f USING (member_id, index_date);

-- Leadership summary by plan type (also a target for natural-language-to-SQL).
CREATE OR REPLACE VIEW gold.v_risk_summary AS
SELECT w.index_date, e.plan_type, count(*) AS members,
       avg(w.ip_admit_90d_risk) AS avg_ip_risk, avg(w.ed_visit_90d_risk) AS avg_ed_risk,
       sum(w.cost_90d_pred) AS predicted_cost_90d,
       sum(CASE WHEN w.ip_admit_90d_pctile >= 0.95 THEN 1 ELSE 0 END) AS top5pct_members
FROM gold.v_care_mgmt_worklist w JOIN silver.enrollment e USING (member_id)
GROUP BY w.index_date, e.plan_type;

-- Example of a feature in pure SQL (cross-check for the PySpark build): ED visits in the 6 months before index.
CREATE OR REPLACE VIEW gold.v_check_ed_visits_6mo AS
SELECT f.member_id, f.index_date, f.ed_visits_6mo AS feature_value, coalesce(c.n, 0) AS sql_value
FROM gold.member_features f
LEFT JOIN (SELECT f2.member_id, f2.index_date, count(*) AS n
           FROM gold.member_features f2 JOIN silver.claims_header ch
             ON ch.member_id = f2.member_id AND ch.claim_type = 'ED'
            AND ch.service_from >= add_months(f2.index_date, -6) AND ch.service_from < f2.index_date
           GROUP BY f2.member_id, f2.index_date) c USING (member_id, index_date)
WHERE f.ed_visits_6mo <> coalesce(c.n, 0);

# Design brief: Healthcare ML platform on mock data

Design brief for the platform: goals, required technologies and the agreed solution design.

## Goal
Leadership wants a realistic solution built on a member-level healthcare feature table (101 columns: Charlson flags,
CMS-HCC, LACE, HOSPITAL, NYU ED, utilization, cost, labs, vitals) that uses **all** of these technologies
(non-negotiable; we may add more but cannot drop any):
- ML model creation and maintenance; production-grade algorithms
- Large structured + unstructured data analysis in Python
- Supervised and unsupervised learning
- Databricks + SQL; AWS/Azure cloud architecture
- Deep learning
- MLOps with MLflow (deployment + inference)
- Identity access graph / knowledge graphs / graph modelling
- LLMs, RAG, evaluation frameworks

No real data is available, so we generate mock data.

## Agreed solution design: integrated care-management risk platform
1. **Supervised:** 30-day readmission and 90-day ED risk (LightGBM/XGBoost champion, LACE/HOSPITAL baselines),
   next-12-month cost (Tweedie). Deep-learning challenger: FT-Transformer/TabNet, or a GRU over claim sequences.
   Metrics: AUROC, AUPRC, calibration, precision@top-k.
2. **Unsupervised:** member segmentation (UMAP + HDBSCAN / k-prototypes); Isolation Forest anomaly detection.
3. **Knowledge graph:** Member–Provider–Facility–Diagnosis–HCC graph. Uses: care fragmentation, provider pathways
   (Louvain), HCC gap suspecting via link prediction (GraphSAGE), Node2Vec embeddings fed back into the models.
   Stack: GraphFrames on Databricks, or Neo4j / Neptune / Cosmos DB.
4. **LLM + RAG care-manager copilot:** risk score + SHAP drivers + guideline/policy corpus → cited outreach brief.
   Also natural language → SQL for leadership. Evaluation: RAGAS / MLflow LLM evaluate, retrieval recall@k,
   hallucination check against the SHAP drivers, clinician rubric, PHI-leak tests.
5. **MLOps:** Delta bronze/silver/gold, Unity Catalog, Feature Store, MLflow registry (champion/challenger),
   Workflows batch scoring + Model Serving, Lakehouse Monitoring (drift, fairness by gender/ethnicity), retraining.
6. **Identity access graph:** PHI access governance (user → role → Unity Catalog grant → PHI table/column), with
   anomalous-access detection from audit logs. This is a governance feature, not a clinical model.

Phasing: models + MLOps → segmentation + graph → RAG copilot + evals → monitoring and the access graph.

## What exists now (this folder)
- `reference.py`: code sets (Charlson ICD-10 map, CMS-HCC map + V24-approx weights, NYU ED probabilities, LOINC, UB-04 discharge codes)
- `generate_raw.py`: synthetic raw tables in `data/raw/`: members, enrollment, claims_header, claims_dx, labs, vitals
  (5,000 members, ~62k claims). A hidden frailty variable drives correlations.
- `build_features.py`: derives `data/features/member_features.{csv,parquet}` (all 101 columns) and `labels.csv`
  (ip_admit_next_90d ~5%, ed_visit_next_90d ~12%, total_paid_next_90d). Index date 2026-07-01, no leakage.
- `README.md`: the ideal raw schema (837/835/834/HL7/FHIR → OMOP/claims warehouse) and the derivation of every column.
- `.venv/`: local Python env (pandas, numpy, pyarrow)

Assumption: `i_score` / `t_score` / `a_los_score` naming is ambiguous (LACE "A" vs HOSPITAL "A"). Our mapping is documented in the README.

## Next steps (not started)
- Build the readmission/ED model with MLflow tracking (Databricks-ready notebook), or
- Port `build_features.py` to Databricks SQL / PySpark first
- Then: segmentation, graph tables (member–provider edges from claims_header), mock unstructured notes + RAG corpus

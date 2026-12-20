"""Train and evaluate the email threat classifier (5 classes), log + register in MLflow.

Model: TF-IDF (word 1-2 grams + char 3-5 grams) on subject+body, hstacked with scaled structured header/URL/
attachment features -> multinomial logistic regression. Challenger for comparison: LightGBM on structured features only.

Three evaluations, from optimistic to honest:
  1. random split        stratified 80/20 over training families (templates seen in both sides: optimistic)
  2. family held out     ~1/3 of template families per class are never trained on (new phrasing of known attacks)
  3. novel attacks       quishing, device-code phishing and polished vendor-compromise BEC, never trained on
Operating point: the malicious-vs-benign threshold is set to 1% benign false-positive rate on the training side's
validation fold, then applied unchanged to each test set.

    python -m threats.email_threats.train_email [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from threats import config as C
from threats.email_threats.features import BASE_STRUCT
from threats.email_threats.features import structured as _structured
from threats.email_threats.model import EmailModel

def structured(df):
    """Header features for the LightGBM challenger (without the experimental sender-context columns)."""
    return _structured(df)[BASE_STRUCT]


CLASSES = ["benign", "credential_phish", "bec_payment", "malware", "callback_phish"]


def thr_at_fpr(y_benign, p_mal, fpr=0.01):
    return float(np.quantile(p_mal[y_benign], 1 - fpr))


def binary_report(name, df, p_mal, thr):
    y = (df.label != "benign").to_numpy()
    pred = p_mal >= thr
    out = {"set": name, "n": int(len(df)), "n_malicious": int(y.sum()),
           "auprc": float(average_precision_score(y, p_mal)) if 0 < y.sum() < len(y) else None,
           "recall_malicious": float(pred[y].mean()) if y.any() else None,
           "benign_fpr": float(pred[~y].mean()) if (~y).any() else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    df = pd.read_parquet(C.EMAILS_PATH)
    known = df[~df.novel].reset_index(drop=True)
    novel = df[df.novel].reset_index(drop=True)
    rng = np.random.default_rng(3)
    results, per_class = [], {}

    # 1. random split ------------------------------------------------------------------------------------------------
    tr, te = train_test_split(known, test_size=0.2, stratify=known.label, random_state=0)
    trf, va = train_test_split(tr, test_size=0.15, stratify=tr.label, random_state=0)
    m = EmailModel().fit(trf, trf.label)
    m.threshold = thr_at_fpr((va.label == "benign").to_numpy(), m.p_malicious(va))
    results.append(binary_report("random_split", te, m.p_malicious(te), m.threshold) | {"macro_f1": f1_score(te.label, m.predict(te), average="macro")})
    per_class["random_split"] = classification_report(te.label, m.predict(te), output_dict=True, zero_division=0)

    # 2. family held out, repeated over 5 random draws of held-out families (one draw is too noisy to report) ------
    fh_rows = []
    for rep_i in range(5):
        held = []
        for lab in CLASSES:
            fams = sorted(known.loc[known.label == lab, "family"].unique())
            held += list(rng.choice(fams, size=max(1, len(fams) // 3), replace=False))
        trh, teh = known[~known.family.isin(held)], known[known.family.isin(held)]
        trh_f, vah = train_test_split(trh, test_size=0.15, stratify=trh.label, random_state=rep_i)
        mh = EmailModel().fit(trh_f, trh_f.label)
        mh.threshold = thr_at_fpr((vah.label == "benign").to_numpy(), mh.p_malicious(vah))
        r = binary_report(f"family_held_out_{rep_i}", teh, mh.p_malicious(teh), mh.threshold)
        r["macro_f1"] = f1_score(teh.label, mh.predict(teh), average="macro")
        r["held_out_families"] = held
        fh_rows.append(r)
        if rep_i == 0:
            per_class["family_held_out"] = classification_report(teh.label, mh.predict(teh), output_dict=True, zero_division=0)
    fh = pd.DataFrame(fh_rows)
    agg = {"set": "family_held_out_mean_of_5", "n": int(fh.n.mean()), "n_malicious": int(fh.n_malicious.mean())}
    for k in ("auprc", "recall_malicious", "benign_fpr", "macro_f1"):
        agg[k] = float(fh[k].mean())
        agg[k + "_sd"] = float(fh[k].std())
    results.append(agg)
    family_runs = fh_rows

    # 3. novel attacks: champion trained on everything known -------------------------------------------------------
    trc, vac = train_test_split(known, test_size=0.15, stratify=known.label, random_state=1)
    champ = EmailModel().fit(trc, trc.label)
    champ.threshold = thr_at_fpr((vac.label == "benign").to_numpy(), champ.p_malicious(vac))
    nov_eval = pd.concat([novel, vac[vac.label == "benign"]])
    results.append(binary_report("novel_attacks", nov_eval, champ.p_malicious(nov_eval), champ.threshold))
    pm = champ.p_malicious(novel)
    novel_by_family = {f: float((pm[novel.family == f] >= champ.threshold).mean()) for f in sorted(novel.family.unique())}

    # challenger: LightGBM on structured only (same random split) -----------------------------------------------------
    lg = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, class_weight="balanced")
    lg.fit(structured(trf), trf.label)
    p_lg = 1 - lg.predict_proba(structured(te))[:, list(lg.classes_).index("benign")]
    thr_lg = thr_at_fpr((va.label == "benign").to_numpy(), 1 - lg.predict_proba(structured(va))[:, list(lg.classes_).index("benign")])
    results.append(binary_report("random_split_lgbm_struct_only", te, p_lg, thr_lg))
    p_lg_nov = 1 - lg.predict_proba(structured(novel))[:, list(lg.classes_).index("benign")]
    novel_by_family_lgbm = {f: float((p_lg_nov[novel.family == f] >= thr_lg).mean()) for f in sorted(novel.family.unique())}

    joblib.dump(champ, C.ARTIFACT_DIR / "email_model.joblib")
    rep = dict(results=results, family_held_out_runs=family_runs, novel_recall_by_family=novel_by_family, novel_recall_by_family_lgbm_struct=novel_by_family_lgbm,
               per_class=per_class, n_train_emails=int(len(trc)), champion_threshold=champ.threshold)
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUTPUT_DIR / "email_eval.json").write_text(json.dumps(rep, indent=2, default=str))
    res = pd.DataFrame(results).drop(columns=["held_out_families"], errors="ignore").round(4)
    pc = lambda k: pd.DataFrame(per_class[k]).T.loc[CLASSES, ["precision", "recall", "f1-score", "support"]].round(3)  # noqa: E731
    md = ["# Email threat classifier evaluation (synthetic corpus)", "",
          "Threshold: 1% benign false-positive rate on a validation fold, applied unchanged to each test set.", "",
          res.to_markdown(index=False), "",
          "Family-held-out runs (held-out families, benign FPR, malicious recall):", "",
          *[f"- {', '.join(r['held_out_families'])}: FPR {r['benign_fpr']:.3f}, recall {r['recall_malicious']:.3f}" for r in family_runs], "",
          "## Per class, random split", "", pc("random_split").to_markdown(), "",
          "## Per class, family held out (first draw)", "", pc("family_held_out").to_markdown(), "",
          "## Novel attacks: share caught (TF-IDF + headers champion vs LightGBM on headers only)", "",
          pd.DataFrame({"champion": novel_by_family, "lgbm_struct_only": novel_by_family_lgbm}).round(3).to_markdown(), ""]
    (C.OUTPUT_DIR / "email_eval.md").write_text("\n".join(md))
    print("\n".join(md))
    for i in range(3):  # example explanations
        r = novel.iloc[[i * 150]]
        print(r.family.iloc[0], champ.predict(r)[0], round(float(champ.p_malicious(r)[0]), 3), champ.explain(r))
    if not a.no_mlflow:
        log_mlflow(champ, rep, trc.head(3))


def log_mlflow(model, rep, example):
    mlflow, mcfg = C.setup_mlflow()
    if mlflow is None:
        return
    from mlflow.tracking import MlflowClient
    C.set_experiment(mlflow, mcfg, "threats_email_detection")
    with mlflow.start_run(run_name="email_classifier") as run:
        mlflow.set_tags({"mlops.kind": "training", "domain": "security", "data": "synthetic"})
        mlflow.log_params({"model": "tfidf_word_char+headers -> logreg", "threshold": round(model.threshold, 4),
                           "train_emails": rep["n_train_emails"]})
        for r in rep["results"]:
            for k in ("auprc", "recall_malicious", "benign_fpr", "macro_f1"):
                if r.get(k) is not None:
                    mlflow.log_metric(f"{r['set']}_{k}", float(r[k]))
        for f, v in rep["novel_recall_by_family"].items():
            mlflow.log_metric(f"novel_recall_{f}", v)
        mlflow.log_artifact(str(C.OUTPUT_DIR / "email_eval.md"), "evaluation")
        name = C.registered_name(mlflow, mcfg, "email_classifier")
        info = mlflow.sklearn.log_model(model, name="email_classifier", registered_model_name=name,
                                        code_paths=[str(C.THREATS_DIR)], serialization_format="cloudpickle")
        client = MlflowClient()
        v = info.registered_model_version
        try:
            client.get_model_version_by_alias(name, mcfg.CHAMPION)
            client.set_registered_model_alias(name, mcfg.CHALLENGER, v)
        except Exception:
            client.set_registered_model_alias(name, mcfg.CHAMPION, v)
        print(f"registered {name} v{v}; run {run.info.run_id}")


if __name__ == "__main__":
    main()

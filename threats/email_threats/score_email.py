"""Score one email (JSON with the corpus columns) or a parquet/CSV batch with the trained email classifier.

    python -m threats.email_threats.score_email --json '{"from_display": "...", "from_domain": "...", ...}'
    python -m threats.email_threats.score_email --file some_emails.parquet --out scored.csv
Missing header fields default to the "unknown / not authenticated" values.
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from threats import config as C

DEFAULTS = dict(from_display="", from_addr="", subject="", body="", urls="", attachments="", from_domain="unknown.example",
                reply_to_domain=None, return_path_domain=None, spf="none", dkim="none", dmarc="none",
                domain_age_days=0, first_time_sender=1)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    for k, v in DEFAULTS.items():
        if k not in df:
            df[k] = v
    df["reply_to_domain"] = df.reply_to_domain.fillna(df.from_domain)
    df["return_path_domain"] = df.return_path_domain.fillna(df.from_domain)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--file")
    ap.add_argument("--out")
    a = ap.parse_args()
    model = joblib.load(C.ARTIFACT_DIR / "email_model.joblib")
    df = prepare(pd.DataFrame([json.loads(a.json)]) if a.json else
                 (pd.read_parquet(a.file) if a.file.endswith(".parquet") else pd.read_csv(a.file)))
    df["verdict"] = model.predict(df)
    df["p_malicious"] = model.p_malicious(df).round(4)
    if len(df) == 1:
        print(json.dumps(dict(verdict=df.verdict.iloc[0], p_malicious=float(df.p_malicious.iloc[0]),
                              threshold=round(model.threshold, 4), reasons=model.explain(df)), indent=2))
    else:
        print(df.verdict.value_counts().to_string())
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

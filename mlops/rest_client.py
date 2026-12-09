"""Call the REST endpoint (local `mlflow models serve` or Databricks Model Serving) with a few members.

    python -m mlops.rest_client --task ip90 --port 5001 --n 3
    python -m mlops.rest_client --url https://<workspace>/serving-endpoints/ip_admit_90d_risk/invocations --token $DATABRICKS_TOKEN
"""
from __future__ import annotations

import argparse
import json
import urllib.request

import numpy as np

from mlops import config, data


def build_payload(n: int = 3, top_n: int = 3) -> dict:
    df = data.load_features().head(n).drop(columns=list(config.NON_FEATURES), errors="ignore")
    df = df.replace({np.nan: None})
    return {"dataframe_split": json.loads(df.to_json(orient="split", index=False)),
            "params": {"top_n": top_n, "explain": True}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="ip90")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--url")
    ap.add_argument("--token")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    url = a.url or f"http://127.0.0.1:{a.port}/invocations"
    headers = {"Content-Type": "application/json"}
    if a.token:
        headers["Authorization"] = f"Bearer {a.token}"
    req = urllib.request.Request(url, data=json.dumps(build_payload(a.n)).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        print(json.dumps(json.loads(r.read()), indent=2))


if __name__ == "__main__":
    main()

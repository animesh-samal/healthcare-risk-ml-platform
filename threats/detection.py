"""The detector's decision logic, shared by offline evaluation and the live stream: models + rules -> alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from threats.features import CATEGORICAL, FEATURES
from threats.rules import RULES, apply_rules

IP_KEYED = {"credential_stuffing", "password_spray"}


def iforest_matrix(X: pd.DataFrame) -> np.ndarray:
    """Isolation Forest inputs: heavy-tailed counts log-scaled, categorical codes one-hot."""
    num = X.drop(columns=CATEGORICAL).clip(lower=0)
    parts = [np.log1p(num.to_numpy(dtype=np.float64))]
    for c, k in (("evt_code", 12), ("actor_code", 4), ("asn_code", 4)):
        v = X[c].to_numpy().astype(int)
        parts.append(np.eye(k + 1)[np.where(v < 0, k, v)][:, :k])
    return np.hstack(parts)


class Detector:
    """bundle = dict(clf, classes, clf_threshold, iforest, if_threshold)."""

    def __init__(self, bundle: dict):
        self.b = bundle

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[FEATURES]
        for c in CATEGORICAL:
            X = X.assign(**{c: X[c].astype("int32")})
        proba = self.b["clf"].predict_proba(X)
        classes = list(self.b["classes"])
        p_attack = 1.0 - proba[:, classes.index("benign")]
        attack_proba = proba.copy(); attack_proba[:, classes.index("benign")] = -1
        clf_type = np.array(classes)[attack_proba.argmax(1)]
        anomaly = -self.b["iforest"].score_samples(iforest_matrix(X))  # higher = more anomalous
        R = apply_rules(X)
        out = pd.DataFrame({"p_attack": p_attack, "clf_type": clf_type, "anomaly": anomaly}, index=X.index)
        out["clf_hit"] = p_attack >= self.b["clf_threshold"]
        out["anomaly_hit"] = anomaly >= self.b["if_threshold"]
        out["rule_hit"] = R.any(axis=1).to_numpy()
        first_rule = R.idxmax(axis=1).where(R.any(axis=1))
        out["rule"] = first_rule
        # alert type: a rule's type wins (most specific), then the classifier's, then "anomaly"
        rtype = first_rule.map(lambda r: RULES[r][0] if isinstance(r, str) else None)
        out["alert"] = out.rule_hit | out.clf_hit | out.anomaly_hit
        out["alert_type"] = np.where(out.rule_hit, rtype, np.where(out.clf_hit, clf_type, np.where(out.anomaly_hit, "anomaly", "")))
        out["source"] = np.where(out.rule_hit, "rule", np.where(out.clf_hit, "classifier", np.where(out.anomaly_hit, "anomaly", "")))
        return out


class AlertDeduper:
    """Suppress repeat alerts for the same (type, entity) within `window_ms`; what an analyst would actually see."""

    def __init__(self, window_ms: int = 15 * 60_000):
        self.window, self.last = window_ms, {}

    def entity(self, alert_type, event) -> str:
        return event["src_ip"] if alert_type in IP_KEYED else event["user_id"]

    def offer(self, alert_type, event) -> bool:
        key = (alert_type, self.entity(alert_type, event))
        ts = int(event["ts"])
        last = self.last.get(key)
        if last is not None and ts - last < self.window:
            return False
        self.last[key] = ts
        return True


class RateMonitor:
    """Population-level streaming detector for distributed attacks that per-IP/per-user features cannot see
    (e.g. credential stuffing through thousands of residential proxies, one attempt per IP).

    Signal: failed logins against usernames that do not exist, per 5-minute bucket (stuffing lists are full of them;
    real members mistype passwords, not usernames). Keeps an exponentially weighted mean/variance of the count (EWMA).
    A bucket alerts when its count is >= `min_count` and more than `z` standard deviations above the running mean.
    Anomalous buckets are not folded into the baseline, so a long attack does not teach the monitor that it is normal.
    Defaults come from threats/tune_rate_monitor.py: a grid search on the train + validation days only (no alert on
    any bucket without attack traffic, then most campaigns flagged, then fastest). The test window was not used.
    """

    def __init__(self, bucket_ms=60_000, alpha=0.005, z=5.0, min_count=5, warmup=100):
        self.bucket_ms, self.alpha, self.z, self.min_count, self.warmup = bucket_ms, alpha, z, min_count, warmup
        self.cur, self.n, self.mean, self.var, self.seen = None, 0, 0.0, 1.0, 0

    def _close(self, bucket):
        return self.observe(bucket, self.n)

    def observe(self, bucket: int, x: int):
        """Close one bucket with count `x`; returns a window alert dict or None. `update` calls this for every bucket,
        empty ones included; offline replays can call it directly with pre-aggregated counts."""
        sd = max(self.var ** 0.5, 1.0)
        zscore = (x - self.mean) / sd
        alert = self.seen >= self.warmup and x >= self.min_count and zscore >= self.z
        if not alert:
            d = x - self.mean
            self.mean += self.alpha * d
            self.var = (1 - self.alpha) * (self.var + self.alpha * d * d)
        self.seen += 1
        return dict(bucket_start=bucket * self.bucket_ms, failed_logins=x, ewma=round(self.mean, 2),
                    z=round(zscore, 1)) if alert else None

    def update(self, ts: int, is_failed_login: bool):
        """Feed every event (keeps the clock moving); returns a list of window alerts for buckets that just closed."""
        b = ts // self.bucket_ms
        out = []
        if self.cur is None:
            self.cur = b
        while b > self.cur:  # close finished buckets, including empty ones
            r = self._close(self.cur)
            if r:
                out.append(r)
            self.cur += 1
            self.n = 0
        if is_failed_login:
            self.n += 1
        return out

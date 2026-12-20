"""Tune the population-level RateMonitor on the train + validation days only, then measure it once on the test window.

The monitor watches one signal: failed logins against usernames that do not exist, per time bucket. It exists for
distributed attacks that per-IP and per-user features cannot see. The novel variant (residential-proxy credential
stuffing) exists only in the test window, so it cannot be tuned on. Instead:

  1. Tuning (days 0-9): grid over bucket size, z threshold, EWMA alpha and minimum count. A setting is admissible if it
     raises no alert on a bucket without attack traffic. Among admissible settings, pick the one that flags the most
     ordinary credential-stuffing and password-spray campaigns, then the fastest median time to first alert, then the
     most conservative z. Ordinary stuffing is a fair stand-in: the monitor ignores IPs, so to it a distributed attack
     is the same kind of spike, only flatter.
  2. Test (days 10-13): one run with the chosen setting. Report every campaign, the novel ones included, and the false
     window alerts. Nothing here feeds back into the choice.

    python -m threats.tune_rate_monitor
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from threats import config as C
from threats.detection import RateMonitor

DAY_MS = 86_400_000
PREVIOUS = dict(bucket_min=5, z=5.0, alpha=0.01, min_count=10)   # hand-picked earlier while looking at all 14 days
LOGIN_ATTACKS = ["credential_stuffing", "password_spray", "residential_proxy_stuffing"]
GRID = dict(bucket_min=[1, 2, 5, 10], z=[3.0, 4.0, 5.0, 6.0, 8.0], alpha=[0.005, 0.01, 0.03], min_count=[5, 10, 20])


def load():
    ev = pd.read_parquet(C.EVENTS_PATH, columns=["event_id", "ts", "event_type", "outcome", "user_id"])
    truth = pd.read_parquet(C.TRUTH_PATH)
    assert (ev.event_id.to_numpy() == truth.event_id.to_numpy()).all()
    known = set(json.loads(C.REFERENCE_PATH.read_text())["known_users"])
    sig = ((ev.event_type == "login") & (ev.outcome == "fail") & ~ev.user_id.isin(known)).to_numpy()
    t0 = pd.Timestamp(C.START).value // 1_000_000
    return ev.ts.to_numpy(), sig, truth, t0


def run_monitor(ts, sig, params):
    """Feed bucket counts straight into the monitor (same arithmetic as per-event updates, much faster)."""
    bucket_ms = params["bucket_min"] * 60_000
    mon = RateMonitor(bucket_ms=bucket_ms, alpha=params["alpha"], z=params["z"], min_count=params["min_count"])
    b = ts // bucket_ms
    counts = pd.Series(sig.astype(int)).groupby(b).sum()
    full = counts.reindex(range(int(b.min()), int(b.max()) + 1), fill_value=0)
    alerts = []
    for bucket, n in full.items():
        r = mon.observe(int(bucket), int(n))
        if r:
            alerts.append(r["bucket_start"])
    return np.array(alerts, dtype=np.int64), bucket_ms


def score(alerts, bucket_ms, truth, lo_ms, hi_ms):
    """Campaign recall / time to alert and false window alerts, for buckets starting in [lo_ms, hi_ms)."""
    a = alerts[(alerts >= lo_ms) & (alerts < hi_ms)]
    att = truth[truth.label.isin(LOGIN_ATTACKS) & (truth.ts >= lo_ms) & (truth.ts < hi_ms)]
    att_buckets = set((att.ts // bucket_ms) * bucket_ms)
    false = [x for x in a if x not in att_buckets]
    rows = []
    for cid, g in att.groupby("campaign_id"):
        start, end = g.ts.min(), g.ts.max()
        hit = a[(a + bucket_ms > start) & (a <= end)]
        rows.append(dict(campaign_id=cid, attack_type=g.label.iloc[0], events=len(g), minutes=round((end - start) / 60_000, 1),
                         detected=bool(len(hit)),
                         # an alert is raised when its bucket closes
                         minutes_to_alert=round((hit.min() + bucket_ms - start) / 60_000, 1) if len(hit) else np.nan,
                         buckets_flagged=int(len(hit))))
    return pd.DataFrame(rows), len(false), len(a)


def choose(ts, sig, truth, t0):
    """Grid search on days 1-9 only. Returns (chosen params, best row, full grid, admissible rows)."""
    tune_hi = t0 + (C.TRAIN_DAYS + C.VALID_DAYS) * DAY_MS
    rows = []
    for bm, z, al, mc in itertools.product(*GRID.values()):
        p = dict(bucket_min=bm, z=z, alpha=al, min_count=mc)
        alerts, bms = run_monitor(ts, sig, p)
        camp, n_false, _ = score(alerts, bms, truth, t0 + DAY_MS, tune_hi)    # day 0 is burn-in
        rows.append(p | dict(false_alerts=n_false, campaigns=len(camp), detected=int(camp.detected.sum()),
                             median_minutes=float(camp.minutes_to_alert.median()) if camp.detected.any() else np.inf))
    grid = pd.DataFrame(rows)
    ok = grid[grid.false_alerts == 0].sort_values(["detected", "median_minutes", "z"], ascending=[False, True, False])
    best = ok.iloc[0]
    chosen = dict(bucket_min=int(best.bucket_min), z=float(best.z), alpha=float(best.alpha), min_count=int(best.min_count))
    return chosen, best, grid, ok


def main():
    ts, sig, truth, t0 = load()
    tune_hi = t0 + (C.TRAIN_DAYS + C.VALID_DAYS) * DAY_MS
    test_lo, test_hi = tune_hi, t0 + C.N_DAYS * DAY_MS
    chosen, best, grid, ok = choose(ts, sig, truth, t0)
    print(f"tuning: {len(grid)} settings, {len(ok)} with no false alerts on days 1-9; chosen {chosen}: "
          f"{int(best.detected)}/{int(best.campaigns)} campaigns, median {best.median_minutes} min")

    prev_alerts, prev_bms = run_monitor(ts, sig, PREVIOUS)
    prev_tune, prev_tune_false, _ = score(prev_alerts, prev_bms, truth, t0 + DAY_MS, tune_hi)
    prev_test, prev_false, _ = score(prev_alerts, prev_bms, truth, test_lo, test_hi)

    alerts, bms = run_monitor(ts, sig, chosen)
    camp, n_false, n_alerts = score(alerts, bms, truth, test_lo, test_hi)
    novel = camp[camp.attack_type.isin(C.NOVEL_ATTACKS)]
    res = dict(chosen=chosen, tuning_window="days 1-9 (train + validation)", test_window="days 10-13",
               admissible_settings=int(len(ok)), grid_size=int(len(grid)),
               tuning=dict(detected=int(best.detected), campaigns=int(best.campaigns), median_minutes=float(best.median_minutes)),
               test=dict(window_alerts=int(n_alerts), false_window_alerts=int(n_false),
                         campaigns_detected=int(camp.detected.sum()), campaigns=int(len(camp)),
                         novel_detected=int(novel.detected.sum()), novel_campaigns=int(len(novel)),
                         novel_minutes_to_alert=novel.minutes_to_alert.tolist()),
               test_campaigns=camp.to_dict(orient="records"),
               previous_setting=dict(params=PREVIOUS, tuning_detected=int(prev_tune.detected.sum()),
                                     tuning_false_alerts=int(prev_tune_false), test_detected=int(prev_test.detected.sum()),
                                     test_false_alerts=int(prev_false),
                                     novel_minutes_to_alert=prev_test[prev_test.attack_type.isin(C.NOVEL_ATTACKS)].minutes_to_alert.tolist()))
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUTPUT_DIR / "rate_monitor_eval.json").write_text(json.dumps(res, indent=2, default=float))
    md = ["# RateMonitor: tuned on days 1-9, measured once on days 10-13", "",
          f"Grid of {len(grid)} settings; {len(ok)} raised no alert on a non-attack bucket during tuning. "
          f"Chosen: {chosen} ({int(best.detected)}/{int(best.campaigns)} tuning campaigns flagged, "
          f"median {best.median_minutes} min to first alert).", "",
          f"Test window: {n_alerts} window alerts, {n_false} on buckets with no attack traffic. "
          f"{int(camp.detected.sum())}/{len(camp)} login-attack campaigns flagged; "
          f"novel residential-proxy campaigns flagged {int(novel.detected.sum())}/{len(novel)}.", "",
          camp.to_markdown(index=False), "",
          f"For comparison, the earlier hand-picked setting {PREVIOUS} flags {int(prev_tune.detected.sum())}/{len(prev_tune)} "
          f"tuning campaigns and {int(prev_test.detected.sum())}/{len(prev_test)} test campaigns, with {prev_false} false "
          "test window alerts.", "",
          "## Ten best admissible settings during tuning", "", ok.head(10).to_markdown(index=False), ""]
    (C.OUTPUT_DIR / "rate_monitor_eval.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

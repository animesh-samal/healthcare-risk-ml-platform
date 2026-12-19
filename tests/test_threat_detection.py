"""Unit tests for the streaming threat detector: sliding windows, no look-ahead, rules, rate monitor, de-dup."""
import numpy as np
import pandas as pd

from threats.detection import AlertDeduper, RateMonitor
from threats.features import FEATURES, StreamFeaturizer, Window, featurize_frame
from threats.rules import apply_rules

T0 = 1_794_787_200_000          # 2026-11-16 00:00 UTC, in ms
MIN = 60_000
REF = {"known_users": [f"u{i}" for i in range(50)] + ["nurse1", "prov_user1"], "caseload": {"nurse1": ["M1", "M2"]},
       "bank_on_file": {"P1": "B1", "P2": "B2", "P3": "B3"}, "provider_patients": {"P1": ["M1"]},
       "provider_user": {"prov_user1": "P1"}}


def ev(ts, event_type="login", user="u1", ip="10.0.0.1", outcome="success", actor="member", **kw):
    base = dict(ts=ts, event_type=event_type, user_id=user, src_ip=ip, outcome=outcome, actor_type=actor,
                asn_type="residential", country="US", lat=41.9, lon=-87.6, device_id="D1", bytes=0)
    return base | kw


def feats(events):
    return pd.DataFrame(featurize_frame(pd.DataFrame(events), REF), columns=FEATURES)


# --- sliding window ------------------------------------------------------------------------------------------------
def test_window_counts_and_expires():
    w = Window(5 * MIN)
    for i, item in enumerate(["a", "b", "a"]):
        w.add(T0 + i * MIN, item)
    assert w.count(T0 + 2 * MIN) == 3 and w.distinct(T0 + 2 * MIN) == 2
    assert w.count(T0 + 5 * MIN) == 2          # the first item is exactly 5 min old: expired
    assert w.count(T0 + 30 * MIN) == 0 and w.distinct(T0 + 30 * MIN) == 0


# --- no look-ahead ---------------------------------------------------------------------------------------------------
def test_features_do_not_depend_on_later_events():
    """A row's features must be identical whatever comes after it in the stream (train/serve consistency)."""
    rng = np.random.default_rng(0)
    past = [ev(T0 + i * 7_000, user=f"u{rng.integers(50)}", ip=f"10.0.0.{rng.integers(5)}",
               outcome=rng.choice(["success", "fail"])) for i in range(300)]
    future_a = [ev(T0 + 3_000_000 + i, user=f"x{i}", ip="6.6.6.6", outcome="fail") for i in range(200)]
    future_b = [ev(T0 + 3_000_000 + i, event_type="view_claim") for i in range(50)]
    a, b = feats(past + future_a), feats(past + future_b)
    pd.testing.assert_frame_equal(a.iloc[:300], b.iloc[:300])


def test_streaming_equals_batch_replay():
    """`update` one event at a time (serving) gives the same vectors as `featurize_frame` (training table)."""
    events = [ev(T0 + i * 11_000, user=f"u{i % 7}", ip=f"10.0.1.{i % 3}", outcome="fail" if i % 4 else "success")
              for i in range(200)]
    f = StreamFeaturizer(REF)
    online = np.array([f.update(e) for e in events], dtype=np.float32)
    np.testing.assert_array_equal(online, featurize_frame(pd.DataFrame(events), REF))


# --- rules -----------------------------------------------------------------------------------------------------------
def test_credential_stuffing_burst_fires_r1_and_benign_does_not():
    benign = [ev(T0 + i * 20_000, user=f"u{i % 50}", ip=f"73.1.{i % 50}.1") for i in range(100)]
    attack = [ev(T0 + 2_000_000 + i * 2_000, user=f"stolen{i}", ip="45.0.0.9", outcome="fail", actor="unknown",
                 asn_type="hosting") for i in range(40)]
    hits = apply_rules(feats(benign + attack))
    assert not hits.iloc[:100].any().any(), "benign traffic raised a rule"
    assert hits.R1_ip_fail_burst.iloc[100:].sum() >= 20


def test_new_device_and_country_then_bank_change_fires_r3():
    history = [ev(T0 + d * 86_400_000, user="prov_user1", actor="provider") for d in range(3)]
    takeover = [ev(T0 + 4 * 86_400_000, user="prov_user1", actor="provider", device_id="EVIL", country="RO",
                   lat=44.4, lon=26.1, asn_type="hosting"),
                ev(T0 + 4 * 86_400_000 + MIN, event_type="change_bank_account", user="prov_user1", actor="provider",
                   provider_id="P1", bank_account_id="B999", device_id="EVIL", country="RO", lat=44.4, lon=26.1)]
    X = feats(history + takeover)
    assert X.sess_new_ctx.iloc[-1] == 2
    hits = apply_rules(X)
    assert hits.R3_new_ctx_sensitive.iloc[-1]
    assert not hits.iloc[:3].any().any()


def test_impossible_travel_fires_r4():
    events = [ev(T0, user="u3"), ev(T0 + 60 * MIN, user="u3", country="RO", lat=44.4, lon=26.1)]  # Chicago -> Bucharest in 1 h
    X = feats(events)
    assert X.geo_kmh.iloc[1] > 900
    assert list(apply_rules(X).R4_impossible_travel) == [False, True]


def test_insider_opening_records_outside_caseload_fires_r5():
    opens = [ev(T0 + 10 * 3_600_000 + i * 30_000, event_type="view_phi_record", user="nurse1", actor="staff",
                member_id=f"M{100 + i}", asn_type="corporate") for i in range(30)]
    X = feats(opens)
    assert X.staff_outside_caseload_1h.iloc[-1] == 30
    assert apply_rules(X).R5_snooping.iloc[-1]


def test_three_providers_sharing_one_bank_account_fires_r7():
    events = [ev(T0 + i * MIN, event_type="change_bank_account", user=f"pu{p}", actor="provider", provider_id=p,
                 bank_account_id="MULE") for i, p in enumerate(["P1", "P2", "P3"])]
    X = feats(events)
    assert list(X.bank_shared_providers) == [1, 2, 3]
    assert list(apply_rules(X).R7_shared_bank) == [False, False, True]


# --- rate monitor ----------------------------------------------------------------------------------------------------
def _feed(mon, counts, bucket_ms=300_000):
    alerts = []
    for b, n in enumerate(counts):
        for k in range(n):
            alerts += mon.update(b * bucket_ms + k, True)
        alerts += mon.update(b * bucket_ms + bucket_ms - 1, False)
    alerts += mon.update(len(counts) * bucket_ms, False)
    return alerts


def test_rate_monitor_flags_spike_not_noise():
    rng = np.random.default_rng(1)
    quiet = list(rng.poisson(3, 300))
    assert _feed(RateMonitor(bucket_ms=300_000), quiet) == []
    alerts = _feed(RateMonitor(bucket_ms=300_000), quiet + [60] * 10)
    assert len(alerts) == 10 and alerts[0]["bucket_start"] == 300 * 300_000


def test_rate_monitor_does_not_learn_a_long_attack_as_normal():
    rng = np.random.default_rng(2)
    alerts = _feed(RateMonitor(bucket_ms=300_000), list(rng.poisson(3, 200)) + [40] * 100)
    assert len(alerts) == 100


def test_rate_monitor_bucket_replay_matches_event_stream():
    """tune_rate_monitor.py feeds pre-aggregated counts through `observe`; it must match per-event `update`."""
    rng = np.random.default_rng(3)
    counts = list(rng.poisson(4, 250)) + [30] * 5 + list(rng.poisson(4, 50))
    streamed = _feed(RateMonitor(bucket_ms=300_000, min_count=5), counts)
    mon = RateMonitor(bucket_ms=300_000, min_count=5)
    replayed = [r for b, n in enumerate(counts) if (r := mon.observe(b, n))]
    assert streamed == replayed and len(replayed) == 5


# --- de-dup ----------------------------------------------------------------------------------------------------------
def test_deduper_suppresses_repeats_within_window():
    d = AlertDeduper(window_ms=15 * MIN)
    e = ev(T0)
    assert d.offer("account_takeover", e)
    assert not d.offer("account_takeover", ev(T0 + 5 * MIN))
    assert d.offer("account_takeover", ev(T0 + 16 * MIN))
    assert d.offer("account_takeover", ev(T0 + 5 * MIN, user="u2"))

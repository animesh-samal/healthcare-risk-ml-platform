"""Online (streaming) feature computation for security events. One code path serves training and serving.

`StreamFeaturizer.update(event)` consumes one event in time order and returns its feature vector, computed only from
that event and earlier ones (no look-ahead), using sliding windows over event time:

  per source IP   5 min / 1 h / 24 h  failures, distinct usernames tried, distinct providers using it, first-seen IP
  per user        1 h failures and distinct IPs; new device / country / network type; geo velocity since the last
                  good login; whether the current session started from a new context (ATO precursor)
  per employee    distinct members opened and opens outside their caseload in the last hour, export bytes in 24 h
  per provider    claims, share of never-seen patients and of top-level E/M codes in the last hour, claim amount vs
                  the provider's own running mean, bank account sharing across providers, bank changed in the last 24 h
  global          failed logins in the last 5 minutes (all IPs), and against non-existent usernames

The offline training table is produced by replaying the stored stream through this same class, so there is no
train/serve skew by construction (tests/test_parity in the README run checks it).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

import numpy as np

EVENT_TYPES = ["login", "view_claim", "view_eob", "view_id_card", "download_eob", "update_address", "eligibility_check",
               "claim_submit", "view_remit", "change_bank_account", "view_phi_record", "export_report"]
ACTORS = ["member", "provider", "staff", "unknown"]
ASN_TYPES = ["residential", "mobile", "corporate", "hosting"]
SENSITIVE = {"change_bank_account", "update_address", "download_eob", "export_report"}

FEATURES = [
    "evt_code", "actor_code", "asn_code", "is_fail", "hour", "off_hours", "user_known", "log_bytes",
    "ip_events_5m", "ip_fails_5m", "ip_users_5m", "ip_users_1h", "ip_fails_1h", "ip_first_seen", "ip_providers_24h",
    "user_fails_1h", "user_ips_1h", "new_device", "new_country", "new_asn_type", "geo_kmh", "sess_new_ctx",
    "sess_sensitive_n", "staff_members_1h", "staff_outside_caseload_1h", "staff_export_mb_24h",
    "prov_claims_1h", "prov_new_patient_frac_1h", "prov_amount_ratio", "prov_high_code_frac_1h",
    "bank_shared_providers", "bank_changed_24h", "global_fails_5m", "global_unknown_user_fails_5m",
]
CATEGORICAL = ["evt_code", "actor_code", "asn_code"]
M5, H1, H24 = 300_000, 3_600_000, 86_400_000


class Window:
    """Sliding window over event time: count of items and number of distinct items."""
    __slots__ = ("span", "q", "c")

    def __init__(self, span):
        self.span, self.q, self.c = span, deque(), Counter()

    def add(self, ts, item=None):
        self.q.append((ts, item))
        self.c[item] += 1
        self.expire(ts)

    def expire(self, ts):
        q, c, lim = self.q, self.c, ts - self.span
        while q and q[0][0] <= lim:
            _, it = q.popleft()
            c[it] -= 1
            if not c[it]:
                del c[it]

    def count(self, ts):
        self.expire(ts)
        return len(self.q)

    def distinct(self, ts):
        self.expire(ts)
        return len(self.c)


def _haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(h)))


class StreamFeaturizer:
    def __init__(self, reference: dict):
        self.known = set(reference["known_users"])
        self.caseload = {e: set(v) for e, v in reference["caseload"].items()}
        self.bank_on_file = dict(reference["bank_on_file"])
        self.prov_patients = {p: set(v) for p, v in reference["provider_patients"].items()}
        self.prov_of_user = reference["provider_user"]
        dd = lambda span: defaultdict(lambda: Window(span))  # noqa: E731
        self.ip_ev5, self.ip_fail5, self.ip_user5 = dd(M5), dd(M5), dd(M5)
        self.ip_user1h, self.ip_fail1h, self.ip_prov24 = dd(H1), dd(H1), dd(H24)
        self.user_fail1h, self.user_ip1h = dd(H1), dd(H1)
        self.staff_mem1h, self.staff_out1h = dd(H1), dd(H1)
        self.prov_claims1h, self.prov_new1h, self.prov_high1h = dd(H1), dd(H1), dd(H1)
        self.global_fail5, self.global_unk5 = Window(M5), Window(M5)
        self.export24 = defaultdict(deque)
        self.seen_ips = set()
        self.devices, self.countries, self.asns = defaultdict(set), defaultdict(set), defaultdict(set)
        self.last_good = {}           # user -> (ts, lat, lon)
        self.session = {}             # user -> [start_ts, new_ctx, n_sensitive]
        self.prov_amt = {}            # provider -> (n, mean)
        self.bank_provs = defaultdict(set)
        self.bank_change_ts = {}
        for p, b in self.bank_on_file.items():
            self.bank_provs[b].add(p)

    def update(self, e: dict) -> list:
        ts = int(e["ts"]); et = e["event_type"]; user = e["user_id"]; ip = e["src_ip"]
        fail = e.get("outcome") == "fail"
        actor = e.get("actor_type") or "unknown"
        known = user in self.known
        hour = (ts // H1) % 24
        nbytes = e.get("bytes") or 0
        loc = (e.get("lat") or 0.0, e.get("lon") or 0.0)

        ip_first = ip not in self.seen_ips
        self.seen_ips.add(ip)
        self.ip_ev5[ip].add(ts)
        new_dev = new_cty = new_asn = 0
        geo_kmh = 0.0
        if et == "login":
            self.ip_user5[ip].add(ts, user)
            self.ip_user1h[ip].add(ts, user)
            if fail:
                self.ip_fail5[ip].add(ts); self.ip_fail1h[ip].add(ts); self.user_fail1h[user].add(ts)
                self.global_fail5.add(ts)
                if not known:
                    self.global_unk5.add(ts)
            self.user_ip1h[user].add(ts, ip)
            if known:
                dev, cty, asn = e.get("device_id"), e.get("country"), e.get("asn_type")
                hist = self.devices[user]
                if hist:  # a brand-new user has no history; "new" only means new relative to history
                    new_dev = int(dev not in hist); new_cty = int(cty not in self.countries[user])
                    new_asn = int(asn not in self.asns[user])
                if not fail:
                    lg = self.last_good.get(user)
                    if lg is not None:
                        hrs = max((ts - lg[0]) / H1, 0.25)
                        geo_kmh = _haversine_km(lg[1:], loc) / hrs
                    self.last_good[user] = (ts, loc[0], loc[1])
                    hist.add(dev); self.countries[user].add(cty); self.asns[user].add(asn)
                    # session context: 0 familiar, 1 new device only, 2 new device + new country/network or >900 km/h
                    strong = new_dev and (new_cty or new_asn or geo_kmh > 900)
                    self.session[user] = [ts, 2 if strong else int(bool(new_dev or new_cty or geo_kmh > 900)), 0]
        sess = self.session.get(user)
        if sess and ts - sess[0] > 2 * H1:
            sess = None
        if sess and et in SENSITIVE:
            sess[2] += 1

        # staff
        staff_m = staff_out = 0
        export_mb = 0.0
        if actor == "staff":
            if et == "view_phi_record":
                m = e.get("member_id")
                self.staff_mem1h[user].add(ts, m)
                if m not in self.caseload.get(user, ()):
                    self.staff_out1h[user].add(ts)
            if et == "export_report":
                self.export24[user].append((ts, nbytes))
            q = self.export24[user]
            while q and q[0][0] <= ts - H24:
                q.popleft()
            export_mb = sum(b for _, b in q) / 1e6
            staff_m = self.staff_mem1h[user].distinct(ts)
            staff_out = self.staff_out1h[user].count(ts) if self.caseload.get(user) else 0

        # provider
        prov = e.get("provider_id") or self.prov_of_user.get(user)
        p_claims = p_new = p_high = 0.0
        amt_ratio = 0.0
        bank_shared = bank_nof = 0
        if prov is not None:
            if et in ("login", "claim_submit", "change_bank_account"):
                self.ip_prov24[ip].add(ts, prov)
            if et == "claim_submit":
                m = e.get("member_id")
                pats = self.prov_patients.setdefault(prov, set())
                is_new = m not in pats
                pats.add(m)
                self.prov_claims1h[prov].add(ts)
                if is_new:
                    self.prov_new1h[prov].add(ts)
                if e.get("procedure_code") == "99215":
                    self.prov_high1h[prov].add(ts)
                amt = float(e.get("amount") or 0)
                n, mean = self.prov_amt.get(prov, (0, 0.0))
                amt_ratio = amt / mean if n >= 5 and mean > 0 else 1.0
                self.prov_amt[prov] = (n + 1, mean + (amt - mean) / (n + 1))
            bank = e.get("bank_account_id")
            if bank:
                if et == "change_bank_account":
                    old = self.bank_on_file.get(prov)
                    if old in self.bank_provs:
                        self.bank_provs[old].discard(prov)
                    self.bank_provs[bank].add(prov)
                    self.bank_on_file[prov] = bank
                    self.bank_change_ts[prov] = ts
                bank_shared = len(self.bank_provs.get(bank, ()))
            c = self.prov_claims1h[prov].count(ts)
            if c:
                p_claims = c
                p_new = self.prov_new1h[prov].count(ts) / c
                p_high = self.prov_high1h[prov].count(ts) / c
            bank_nof = int(ts - self.bank_change_ts.get(prov, -10 * H24) < H24)

        return [
            EVENT_TYPES.index(et) if et in EVENT_TYPES else -1, ACTORS.index(actor),
            ASN_TYPES.index(e.get("asn_type")) if e.get("asn_type") in ASN_TYPES else -1,
            int(fail), hour, int(hour < 6 or hour >= 21), int(known), math.log1p(nbytes),
            self.ip_ev5[ip].count(ts), self.ip_fail5[ip].count(ts), self.ip_user5[ip].distinct(ts),
            self.ip_user1h[ip].distinct(ts), self.ip_fail1h[ip].count(ts), int(ip_first), self.ip_prov24[ip].distinct(ts),
            self.user_fail1h[user].count(ts), self.user_ip1h[user].distinct(ts), new_dev, new_cty, new_asn,
            min(geo_kmh, 20000.0), sess[1] if sess else 0, sess[2] if sess else 0,
            staff_m, staff_out, export_mb, p_claims, p_new, amt_ratio, p_high, bank_shared, bank_nof,
            self.global_fail5.count(ts), self.global_unk5.count(ts),
        ]


def featurize_frame(events, reference, progress_every: int = 0) -> np.ndarray:
    """Replay a time-ordered events DataFrame through the featurizer (offline training table)."""
    f = StreamFeaturizer(reference)
    cols = list(events.columns)
    out = np.empty((len(events), len(FEATURES)), dtype=np.float32)
    for i, row in enumerate(events.itertuples(index=False, name=None)):
        e = dict(zip(cols, row))
        for k, v in e.items():
            if isinstance(v, float) and v != v:  # NaN -> None, as JSON from the stream would have it
                e[k] = None
        out[i] = f.update(e)
        if progress_every and i % progress_every == 0 and i:
            print(f"  featurized {i:,}")
    return out

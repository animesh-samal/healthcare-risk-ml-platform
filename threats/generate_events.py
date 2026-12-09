"""Synthetic security event stream for a health plan's member portal, provider portal and internal PHI apps.

Everything here is SIMULATED. Real members (member_id) and providers (rendering_provider_id) are borrowed from the
platform's mock claims data so the events line up with the rest of the platform; all users, IPs, devices,
geolocations, bank accounts and attacks are invented.

Benign behaviour
  * members log in to the portal (occasional typo'd password), view claims/EOBs/ID cards, rarely change address
  * provider office staff log in on business days, check eligibility, submit claims for their own patients, view remits
  * internal care managers open PHI records of members in their caseload (the high/medium-risk members from the
    ip90 risk scores when those exist) during business hours from corporate IPs; claims processors open random records
  * internet background noise: a trickle of failed logins against non-existent usernames

Attack campaigns (labelled, each with a campaign_id)
  credential_stuffing        hosting-ASN botnet, many usernames (real + non-existent), ~2% success, bursts
  password_spray             a handful of IPs, one or two passwords per account across many accounts, low-and-slow
  account_takeover           new device + new country/ASN login, then EFT/bank change (providers) or address change
                             and bulk EOB download (members)  -- the HHS-OIG-reported EFT diversion pattern
  insider_snooping           an employee opens many records outside their caseload, off-hours, then exports
  fraud_ring_billing         3-6 providers sharing one submit IP and bank account burst high-value claims (99215
                             upcoding) for patients they have never seen
  residential_proxy_stuffing NOVEL, test window only: credential stuffing spread over thousands of residential
                             proxy IPs at ~1 attempt per IP, so per-IP velocity features stay benign-looking

Output (threats/data/): portal_events.parquet (the stream, no labels), event_truth.parquet (labels),
campaigns.csv, reference.json (caseloads, bank accounts on file, usernames: what a real detector would look up).

    python -m threats.generate_events --scale 5 --seed 7   # ~1M events
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from threats import config as C

DAY_MS = 86_400_000
MIN_MS = 60_000

US_METROS = [  # (lat, lon) of a few metros used as homes
    (40.71, -74.0), (34.05, -118.24), (41.88, -87.63), (29.76, -95.37), (33.45, -112.07), (39.95, -75.17),
    (32.78, -96.8), (37.34, -121.89), (30.27, -97.74), (39.77, -86.16), (47.61, -122.33), (39.74, -104.99),
    (42.36, -71.06), (36.16, -86.78), (35.23, -80.84), (25.76, -80.19), (44.98, -93.27), (38.63, -90.2)]
FOREIGN = {"RU": (55.75, 37.62), "CN": (39.9, 116.4), "NG": (6.52, 3.38), "BR": (-23.55, -46.63),
           "VN": (21.03, 105.85), "RO": (44.43, 26.1), "NL": (52.37, 4.9), "IN": (19.08, 72.88)}
EM_CODES = ["99212", "99213", "99214", "99215"]
EM_P = [0.15, 0.45, 0.33, 0.07]
EM_PRICE = {"99212": 60.0, "99213": 95.0, "99214": 140.0, "99215": 195.0}


class Builder:
    def __init__(self, seed: int, scale: float):
        self.rng = np.random.default_rng(seed)
        self.scale = scale
        self.rows: list[dict] = []
        self.t0 = int(pd.Timestamp(C.START).value // 1_000_000)
        self.ip_seq = 0
        self.dev_seq = 0
        self.campaigns: list[dict] = []

    # ---- helpers -------------------------------------------------------------------------------------------
    def new_ip(self, kind: str) -> str:
        self.ip_seq += 1
        a = {"residential": 73, "mobile": 172, "corporate": 10, "hosting": 45, "proxy": 98}[kind]
        n = self.ip_seq
        return f"{a}.{(n >> 16) & 255}.{(n >> 8) & 255}.{n & 255}"

    def new_device(self) -> str:
        self.dev_seq += 1
        return f"D{self.dev_seq:08d}"

    def jitter(self, latlon, km=30):
        d = km / 111.0
        return (latlon[0] + self.rng.normal(0, d / 2), latlon[1] + self.rng.normal(0, d / 2))

    def emit(self, ts, event_type, actor_type, user_id, ip, asn_type, country, latlon, device, ua, outcome="success",
             member_id=None, amount=None, code=None, bank=None, nbytes=0, label="benign", campaign=None, provider_id=None):
        # actor type is what the portal can infer from the username, never from ground truth
        actor_type = {"mem_": "member", "prov": "provider", "emp_": "staff"}.get(str(user_id)[:4], "unknown")
        self.rows.append(dict(ts=int(ts), event_type=event_type, actor_type=actor_type, user_id=user_id, src_ip=ip,
                              asn_type=asn_type, country=country, lat=round(latlon[0], 3), lon=round(latlon[1], 3),
                              device_id=device, user_agent=ua, outcome=outcome, member_id=member_id,
                              provider_id=provider_id, amount=amount, procedure_code=code, bank_account_id=bank,
                              bytes=int(nbytes), label=label, campaign_id=campaign))

    def day_ts(self, day, hour_mu, hour_sd):
        h = float(np.clip(self.rng.normal(hour_mu, hour_sd), 0, 23.99))
        return self.t0 + day * DAY_MS + int(h * 3_600_000)

    @staticmethod
    def is_business_day(day):
        return (pd.Timestamp(C.START) + pd.Timedelta(days=day)).day_of_week < 5


def load_entities(b: Builder):
    members = pd.read_csv(C.RAW_DIR / "members.csv")["member_id"].tolist()
    claims = pd.read_csv(C.RAW_DIR / "claims_header.csv", usecols=["member_id", "rendering_provider_id"])
    prov_members = claims.groupby("rendering_provider_id")["member_id"].apply(lambda s: sorted(set(s))).to_dict()
    providers = sorted(prov_members)
    # caseloads: high/medium tier members from the platform's ip90 scores, else a random 20%
    scores = C.PROJECT_ROOT / "mlops" / "outputs" / "scores" / "ip90_latest.csv"
    if scores.exists():
        s = pd.read_csv(scores, usecols=["member_id", "risk_tier"])
        managed = s.loc[s.risk_tier.isin(["high", "medium"]), "member_id"].tolist()
    else:
        managed = list(b.rng.choice(members, size=len(members) // 5, replace=False))
    return members, providers, prov_members, managed


def simulate(b: Builder):
    rng = b.rng
    members, providers, prov_members, managed = load_entities(b)
    n_days = C.N_DAYS

    # ---- member portal users --------------------------------------------------------------------------------
    m_users = {}
    for m in members:
        if rng.random() < 0.65:  # 65% of members have portal accounts
            home = b.jitter(US_METROS[rng.integers(len(US_METROS))], 40)
            m_users[m] = dict(user=f"mem_{m.lower()}", home=home, ip=b.new_ip("residential"),
                              mobile_ip=b.new_ip("mobile"), devices=[b.new_device() for _ in range(rng.integers(1, 3))],
                              rate=rng.gamma(1.2, 0.25) * b.scale)
    # ---- provider office users ---------------------------------------------------------------------------------
    p_users = {}
    for i, p in enumerate(providers):
        home = b.jitter(US_METROS[rng.integers(len(US_METROS))], 25)
        p_users[p] = dict(user=f"prov_{p.lower()}", home=home, ip=b.new_ip("corporate" if rng.random() < .3 else "residential"),
                          devices=[b.new_device() for _ in range(rng.integers(1, 3))], bank=f"BA{100000 + i}",
                          patients=prov_members[p], rate=rng.gamma(2.0, 3.0) * b.scale)
    # ---- internal staff ------------------------------------------------------------------------------------
    staff = {}
    managed_arr = np.array(managed)
    corp_ips = [b.new_ip("corporate") for _ in range(6)]
    corp_site = (39.77, -86.16)
    for i in range(120):
        role = "care_manager" if i < 80 else "claims_processor"
        cl = list(rng.choice(managed_arr, size=min(45, len(managed_arr)), replace=False)) if role == "care_manager" else []
        staff[f"emp_{i:04d}"] = dict(role=role, caseload=cl, ip=corp_ips[i % len(corp_ips)], device=b.new_device(),
                                     rate=rng.normal(55, 12) * b.scale)

    for day in range(n_days):
        biz = b.is_business_day(day)
        # members
        for m, u in m_users.items():
            for _ in range(rng.poisson(u["rate"])):
                ts = b.day_ts(day, 19 if biz else 13, 4)
                mobile = rng.random() < 0.3
                ip, asn = (u["mobile_ip"], "mobile") if mobile else (u["ip"], "residential")
                dev = u["devices"][rng.integers(len(u["devices"]))]
                if rng.random() < 0.03:  # occasionally a brand-new device (new phone, browser)
                    dev = b.new_device(); u["devices"].append(dev)
                loc = b.jitter(u["home"], 15)
                for _ in range(rng.binomial(2, 0.06)):  # typo'd passwords
                    b.emit(ts, "login", "member", u["user"], ip, asn, "US", loc, dev, "mobile_app" if mobile else "browser", "fail")
                    ts += rng.integers(5_000, 40_000)
                b.emit(ts, "login", "member", u["user"], ip, asn, "US", loc, dev, "mobile_app" if mobile else "browser")
                for _ in range(rng.integers(1, 8)):
                    ts += rng.integers(5_000, 120_000)
                    ev = rng.choice(["view_claim", "view_eob", "view_id_card", "download_eob", "update_address"],
                                    p=[.45, .3, .15, .095, .005])
                    b.emit(ts, ev, "member", u["user"], ip, asn, "US", loc, dev, "browser", member_id=m,
                           nbytes=rng.integers(40_000, 300_000) if ev == "download_eob" else rng.integers(2_000, 20_000))
        # providers
        if biz:
            for p, u in p_users.items():
                for _ in range(rng.poisson(u["rate"] / 6)):
                    ts = b.day_ts(day, 11, 2.5)
                    dev = u["devices"][rng.integers(len(u["devices"]))]
                    loc = b.jitter(u["home"], 3)
                    if rng.random() < 0.04:
                        b.emit(ts, "login", "provider", u["user"], u["ip"], "residential", "US", loc, dev, "browser", "fail")
                        ts += rng.integers(5_000, 30_000)
                    b.emit(ts, "login", "provider", u["user"], u["ip"], "residential", "US", loc, dev, "browser", provider_id=p)
                    for _ in range(rng.integers(2, 10)):
                        ts += rng.integers(10_000, 240_000)
                        pat = u["patients"][rng.integers(len(u["patients"]))] if rng.random() < .93 else members[rng.integers(len(members))]
                        ev = rng.choice(["eligibility_check", "claim_submit", "view_remit"], p=[.35, .5, .15])
                        if ev == "claim_submit":
                            code = rng.choice(EM_CODES, p=EM_P)
                            b.emit(ts, ev, "provider", u["user"], u["ip"], "residential", "US", loc, dev, "browser",
                                   member_id=pat, provider_id=p, amount=round(EM_PRICE[code] * rng.uniform(.9, 1.15), 2),
                                   code=code, bank=u["bank"])
                        else:
                            b.emit(ts, ev, "provider", u["user"], u["ip"], "residential", "US", loc, dev, "browser",
                                   member_id=pat, provider_id=p, nbytes=rng.integers(2_000, 60_000))
                    if rng.random() < 0.002:  # legitimate bank change (practice switches banks)
                        u["bank"] = f"BA{rng.integers(500000, 999999)}"
                        b.emit(ts + 60_000, "change_bank_account", "provider", u["user"], u["ip"], "residential", "US", loc,
                               dev, "browser", provider_id=p, bank=u["bank"])
        # staff
        if biz:
            for e, s in staff.items():
                n = max(0, int(rng.poisson(max(s["rate"], 1))))
                ts = b.day_ts(day, 9, 0.5)
                b.emit(ts, "login", "staff", e, s["ip"], "corporate", "US", corp_site, s["device"], "ehr_client")
                for _ in range(n):
                    ts += rng.integers(30_000, 600_000)
                    if s["role"] == "care_manager" and rng.random() < .92:
                        mm = s["caseload"][rng.integers(len(s["caseload"]))]
                    else:
                        mm = members[rng.integers(len(members))]
                    b.emit(ts, "view_phi_record", "staff", e, s["ip"], "corporate", "US", corp_site, s["device"],
                           "ehr_client", member_id=mm, nbytes=rng.integers(5_000, 50_000))
                if rng.random() < 0.08:  # legit small report export
                    b.emit(ts + 60_000, "export_report", "staff", e, s["ip"], "corporate", "US", corp_site, s["device"],
                           "ehr_client", nbytes=rng.integers(100_000, 2_000_000))
        # background noise: scanners hitting non-existent usernames
        for _ in range(int(rng.poisson(150 * b.scale))):
            ts = b.t0 + day * DAY_MS + int(rng.integers(0, DAY_MS))
            c = rng.choice(list(FOREIGN) + ["US"] * 4)
            loc = FOREIGN.get(c, US_METROS[rng.integers(len(US_METROS))])
            b.emit(ts, "login", "unknown", f"user{rng.integers(1, 99999)}", b.new_ip("hosting" if rng.random() < .5 else "residential"),
                   "hosting", c, b.jitter(loc, 50), b.new_device(), "script", "fail")

    return m_users, p_users, staff, members, managed


# ---- attacks -------------------------------------------------------------------------------------------------
def campaign(b, ctype, day, **meta):
    cid = f"C{len(b.campaigns):03d}_{ctype}"
    b.campaigns.append(dict(campaign_id=cid, attack_type=ctype, day=day, **meta))
    return cid


def attack_credential_stuffing(b, day, m_users, label="credential_stuffing", n_ips=None, per_ip=None, kind="hosting"):
    rng = b.rng
    cid = campaign(b, label, day)
    start = b.t0 + day * DAY_MS + int(rng.integers(0, DAY_MS - 3 * 3_600_000))
    users = [u["user"] for u in m_users.values()]
    if label == "residential_proxy_stuffing":
        n_ips, per_ip, dur = n_ips or 1500, per_ip or 1, 3 * 3_600_000
    else:
        n_ips, per_ip, dur = n_ips or int(rng.integers(30, 120)), per_ip or int(rng.integers(20, 60)), int(rng.integers(20, 60)) * MIN_MS
    victims = []
    for _ in range(n_ips):
        ip = b.new_ip(kind)
        c = rng.choice(list(FOREIGN)) if kind == "hosting" and rng.random() < .7 else "US"
        loc = b.jitter(FOREIGN.get(c, US_METROS[rng.integers(len(US_METROS))]), 50)
        dev = b.new_device()
        asn = "residential" if kind == "proxy" else kind
        t = start + int(rng.integers(0, dur))
        for _ in range(per_ip):
            uname = users[rng.integers(len(users))] if rng.random() < .6 else f"{rng.choice(['john', 'mary', 'admin', 'test'])}{rng.integers(1, 9999)}"
            ok = rng.random() < 0.02 and uname.startswith("mem_")
            b.emit(t, "login", "unknown", uname, ip, asn, c, loc, dev, rng.choice(["script", "browser"]) if kind == "hosting" else "browser",
                   "success" if ok else "fail", label=label, campaign=cid)
            if ok:
                victims.append(uname)
            t += int(rng.integers(200, 4_000)) if kind == "hosting" else int(rng.integers(60_000, 600_000))
    b.campaigns[-1]["n_victims"] = len(victims)
    return cid


def attack_password_spray(b, day, m_users, p_users):
    rng = b.rng
    cid = campaign(b, "password_spray", day)
    users = [u["user"] for u in list(m_users.values()) + list(p_users.values())]
    targets = rng.choice(users, size=int(rng.integers(300, 700)), replace=False)
    ips = [b.new_ip("hosting") for _ in range(int(rng.integers(2, 6)))]
    c = rng.choice(list(FOREIGN))
    t = b.t0 + day * DAY_MS + int(rng.integers(0, DAY_MS // 2))
    for rnd in range(2):  # two passwords, each sprayed across every target
        for i, uname in enumerate(targets):
            ip = ips[i % len(ips)]
            b.emit(t, "login", "unknown", uname, ip, "hosting", c, b.jitter(FOREIGN[c], 20), f"DSPRAY{cid}", "script",
                   "fail", label="password_spray", campaign=cid)
            t += int(rng.integers(3_000, 25_000))
        t += 45 * MIN_MS
    return cid


def attack_ato(b, day, m_users, p_users):
    rng = b.rng
    provider_victim = rng.random() < .5
    pool = p_users if provider_victim else m_users
    key = list(pool)[rng.integers(len(pool))]
    u = pool[key]
    cid = campaign(b, "account_takeover", day, victim=u["user"])
    c = rng.choice(list(FOREIGN) + ["US"])
    loc = b.jitter(FOREIGN.get(c, US_METROS[rng.integers(len(US_METROS))]), 50)
    ip, dev = b.new_ip("hosting" if rng.random() < .7 else "proxy"), b.new_device()
    asn = "hosting" if ip.startswith("45.") else "residential"
    t = b.t0 + day * DAY_MS + int(rng.integers(0, DAY_MS))
    actor = "provider" if provider_victim else "member"
    for _ in range(rng.integers(0, 3)):
        b.emit(t, "login", actor, u["user"], ip, asn, c, loc, dev, "browser", "fail", label="account_takeover", campaign=cid)
        t += int(rng.integers(5_000, 60_000))
    b.emit(t, "login", actor, u["user"], ip, asn, c, loc, dev, "browser", label="account_takeover", campaign=cid,
           provider_id=key if provider_victim else None)
    if provider_victim:
        t += int(rng.integers(30_000, 300_000))
        b.emit(t, "change_bank_account", actor, u["user"], ip, asn, c, loc, dev, "browser", provider_id=key,
               bank=f"BA{rng.integers(900000, 999999)}", label="account_takeover", campaign=cid)
        for _ in range(rng.integers(1, 5)):
            t += int(rng.integers(20_000, 200_000))
            b.emit(t, "view_remit", actor, u["user"], ip, asn, c, loc, dev, "browser", provider_id=key,
                   nbytes=rng.integers(20_000, 80_000), label="account_takeover", campaign=cid)
    else:
        t += int(rng.integers(30_000, 300_000))
        b.emit(t, "update_address", actor, u["user"], ip, asn, c, loc, dev, "browser", member_id=key,
               label="account_takeover", campaign=cid)
        for _ in range(rng.integers(5, 25)):
            t += int(rng.integers(3_000, 30_000))
            b.emit(t, "download_eob", actor, u["user"], ip, asn, c, loc, dev, "browser", member_id=key,
                   nbytes=rng.integers(40_000, 300_000), label="account_takeover", campaign=cid)
    return cid


def attack_insider(b, day, staff, members):
    rng = b.rng
    e = list(staff)[rng.integers(len(staff))]
    s = staff[e]
    cid = campaign(b, "insider_snooping", day, employee=e)
    t = b.t0 + day * DAY_MS + int(rng.choice([rng.integers(20, 23), rng.integers(0, 5)]) * 3_600_000)
    for _ in range(rng.integers(60, 200)):
        t += int(rng.integers(5_000, 40_000))
        b.emit(t, "view_phi_record", "staff", e, s["ip"], "corporate", "US", (39.77, -86.16), s["device"], "ehr_client",
               member_id=members[rng.integers(len(members))], nbytes=rng.integers(5_000, 50_000), label="insider_snooping", campaign=cid)
    b.emit(t + 120_000, "export_report", "staff", e, s["ip"], "corporate", "US", (39.77, -86.16), s["device"], "ehr_client",
           nbytes=rng.integers(5_000_000, 40_000_000), label="insider_snooping", campaign=cid)
    return cid


def attack_fraud_ring(b, day, p_users, members):
    rng = b.rng
    ring = list(rng.choice(list(p_users), size=int(rng.integers(3, 7)), replace=False))
    cid = campaign(b, "fraud_ring_billing", day, providers=";".join(ring))
    ip = b.new_ip("residential")
    bank = f"BA{rng.integers(900000, 999999)}"
    loc = b.jitter(US_METROS[rng.integers(len(US_METROS))], 10)
    dev = b.new_device()
    t = b.t0 + day * DAY_MS + int(rng.integers(8, 18) * 3_600_000)
    for p in ring:
        u = p_users[p]
        b.emit(t, "login", "provider", u["user"], ip, "residential", "US", loc, dev, "browser", provider_id=p,
               label="fraud_ring_billing", campaign=cid)
        t += 30_000
        b.emit(t, "change_bank_account", "provider", u["user"], ip, "residential", "US", loc, dev, "browser",
               provider_id=p, bank=bank, label="fraud_ring_billing", campaign=cid)
        for _ in range(rng.integers(15, 50)):
            t += int(rng.integers(5_000, 40_000))
            code = rng.choice(EM_CODES, p=[.0, .05, .2, .75])
            b.emit(t, "claim_submit", "provider", u["user"], ip, "residential", "US", loc, dev, "browser",
                   member_id=members[rng.integers(len(members))], provider_id=p,
                   amount=round(EM_PRICE[code] * rng.uniform(1.0, 1.6), 2), code=code, bank=bank,
                   label="fraud_ring_billing", campaign=cid)
    return cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=5.0, help="multiplies benign activity rates (volume)")
    a = ap.parse_args()
    b = Builder(a.seed, a.scale)
    m_users, p_users, staff, members, managed = simulate(b)
    rng = b.rng
    test_start = C.TRAIN_DAYS + C.VALID_DAYS
    for day in range(C.N_DAYS):
        if rng.random() < .55: attack_credential_stuffing(b, day, m_users)
        if rng.random() < .35: attack_password_spray(b, day, m_users, p_users)
        for _ in range(rng.poisson(2.0)): attack_ato(b, day, m_users, p_users)
        if rng.random() < .40: attack_insider(b, day, staff, members)
        if rng.random() < .35: attack_fraud_ring(b, day, p_users, members)
        if day >= test_start and day % 2 == 0:
            attack_credential_stuffing(b, day, m_users, label="residential_proxy_stuffing", kind="proxy")
    # every attack type at least once in each split, so evaluation is never empty
    for lo, hi in [(0, C.TRAIN_DAYS), (C.TRAIN_DAYS, test_start), (test_start, C.N_DAYS)]:
        have = {c["attack_type"] for c in b.campaigns if lo <= c["day"] < hi}
        d = int(rng.integers(lo, hi))
        if "credential_stuffing" not in have: attack_credential_stuffing(b, d, m_users)
        if "password_spray" not in have: attack_password_spray(b, d, m_users, p_users)
        if "insider_snooping" not in have: attack_insider(b, d, staff, members)
        if "fraud_ring_billing" not in have: attack_fraud_ring(b, d, p_users, members)

    df = pd.DataFrame(b.rows).sort_values("ts", kind="stable").reset_index(drop=True)
    df.insert(0, "event_id", [f"E{i:09d}" for i in range(len(df))])
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["label", "campaign_id"]).to_parquet(C.EVENTS_PATH, index=False)
    df[["event_id", "ts", "label", "campaign_id"]].to_parquet(C.TRUTH_PATH, index=False)
    pd.DataFrame(b.campaigns).to_csv(C.CAMPAIGNS_PATH, index=False)
    ref = dict(caseload={e: s["caseload"] for e, s in staff.items()},
               staff_role={e: s["role"] for e, s in staff.items()},
               bank_on_file={p: u["bank"] for p, u in p_users.items()},
               provider_patients={p: u["patients"] for p, u in p_users.items()},
               provider_user={u["user"]: p for p, u in p_users.items()},
               known_users=sorted([u["user"] for u in m_users.values()] + [u["user"] for u in p_users.values()] + list(staff)))
    C.REFERENCE_PATH.write_text(json.dumps(ref))
    print(f"events: {len(df):,}  attack events: {(df.label != 'benign').sum():,}  campaigns: {len(b.campaigns)}")
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main()

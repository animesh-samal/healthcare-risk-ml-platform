"""Email features: header/authentication, sender reputation, URL, attachment and lexical signals, plus text.

Structured signals are the detection ideas in RESEARCH.md made concrete; text (TF-IDF over subject + body, word and
character n-grams) catches wording the hand features miss and is robust to the typo tricks used to dodge keyword lists.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TRUSTED = ["riverbendortho.example", "claimbridge.example", "medsupplyco.example", "paylinehr.example",
           "northpointclinic.example", "summitcardiology.example", "harborimaging.example", "lakeshorehp.example"]
FREEMAIL = {"gmail.example", "outlook.example", "yahoo.example"}
SHORTENERS = {"bit.example", "tinyurl.example"}
RISKY_EXT = {"html": 3, "htm": 3, "iso": 3, "img": 3, "docm": 3, "xlsm": 3, "zip": 2, "exe": 3, "js": 3,
             "png": 1, "jpg": 1, "pdf": 0.5, "docx": 0.2, "xlsx": 0.2}
URGENCY = r"\b(urgent|immediately|immediatly|asap|within 24 hours|today|suspend\w*|expire\w*|final notice|avoid)\b"
PAYMENT = r"\b(bank\w*|eft|wire|remit\w*|account (on file|below)|direct deposit|gift cards?|routing|new account|paymn?ents?)\b"
CREDS = r"\b(verify|verfy|sign in|log ?in|credentials|password|re-?enroll\w*|mfa|scan)\b"
PHONE = r"\(\d{3}\) \d{3}-\d{4}"
DEVICE_CODE = r"devicelogin|device ?code|enter the code"

STRUCT = ["spf_fail", "dkim_missing", "dmarc_fail", "from_freemail", "from_trusted", "lookalike_dist",
          "reply_to_mismatch", "return_path_mismatch", "log_domain_age", "new_domain", "first_time_sender",
          "display_has_org_word", "n_urls", "url_ip_literal", "url_shortener", "url_punycode", "url_off_domain",
          "attach_risk", "attach_image_only", "n_urgency", "n_payment", "n_creds", "has_phone", "phone_no_url",
          "device_code_lure", "body_len_log", "short_body_with_attachment"]
# Sender context (experimental, used only with EmailModel(use_context=True)): the same topic words ("update your EFT",
# "reset your password") are routine from an established, authenticated partner and suspicious from anyone else.
# Without them the champion learned "payment words mean BEC" and flags unseen legitimate families.
CONTEXT_TOPICS = ["n_payment", "n_creds", "n_urgency", "has_phone", "attach_risk", "url_off_domain"]
CONTEXT = ["established_sender"] + [f"{c}_x_unestablished" for c in CONTEXT_TOPICS]
BASE_STRUCT = list(STRUCT)                     # what the champion and the LightGBM challenger use
STRUCT = STRUCT + CONTEXT


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lookalike_distance(domain: str) -> float:
    """Edit distance to the closest trusted partner domain; 0 = exact trusted, small > 0 = lookalike, large = unrelated.
    Hyphen/suffix tricks (riverbend-ortho, lakeshorehp-portal) are normalised first."""
    if domain in TRUSTED:
        return 0.0
    base = domain.replace("-", "").split(".")[0]
    best = min(_lev(base, t.split(".")[0]) for t in TRUSTED)
    contains = any(t.split(".")[0] in base for t in TRUSTED)
    return 1.0 if contains else float(min(best, 10))


def structured(df: pd.DataFrame) -> pd.DataFrame:
    text = (df.subject.fillna("") + " " + df.body.fillna("")).str.lower()
    urls = df.urls.fillna("")
    att = df.attachments.fillna("")
    url_doms = urls.apply(lambda s: [re.sub(r"^https?://", "", u).split("/")[0] for u in s.split()])
    f = pd.DataFrame(index=df.index)
    f["spf_fail"] = df.spf.isin(["fail", "softfail"]).astype(int)
    f["dkim_missing"] = (df.dkim != "pass").astype(int)
    f["dmarc_fail"] = (df.dmarc != "pass").astype(int)
    f["from_freemail"] = df.from_domain.isin(FREEMAIL).astype(int)
    f["from_trusted"] = df.from_domain.isin(TRUSTED).astype(int)
    f["lookalike_dist"] = df.from_domain.apply(lambda d: 10.0 if d in FREEMAIL else lookalike_distance(d))
    f["reply_to_mismatch"] = (df.reply_to_domain != df.from_domain).astype(int)
    f["return_path_mismatch"] = (df.return_path_domain != df.from_domain).astype(int)
    f["log_domain_age"] = np.log1p(df.domain_age_days)
    f["new_domain"] = (df.domain_age_days < 90).astype(int)
    f["first_time_sender"] = df.first_time_sender.astype(int)
    f["display_has_org_word"] = df.from_display.str.contains(r"Billing|CEO|Dr\.|Office|Services|Desk", regex=True).astype(int)
    f["n_urls"] = url_doms.apply(len)
    f["url_ip_literal"] = url_doms.apply(lambda ds: int(any(re.fullmatch(r"[\d.]+", d) for d in ds)))
    f["url_shortener"] = url_doms.apply(lambda ds: int(any(d in SHORTENERS for d in ds)))
    f["url_punycode"] = url_doms.apply(lambda ds: int(any(d.startswith("xn--") for d in ds)))
    f["url_off_domain"] = [int(any(not (d == fd or d.endswith("." + fd)) for d in ds)) for ds, fd in zip(url_doms, df.from_domain)]
    exts = att.apply(lambda s: [a.rsplit(".", 1)[-1].lower() for a in s.split()])
    f["attach_risk"] = exts.apply(lambda es: max([RISKY_EXT.get(e, 1) for e in es], default=0))
    f["attach_image_only"] = exts.apply(lambda es: int(bool(es) and all(e in ("png", "jpg", "gif") for e in es)))
    f["n_urgency"] = text.str.count(URGENCY)
    f["n_payment"] = text.str.count(PAYMENT)
    f["n_creds"] = text.str.count(CREDS)
    f["has_phone"] = text.str.contains(PHONE, regex=True).astype(int)
    f["phone_no_url"] = ((f.has_phone == 1) & (f.n_urls == 0)).astype(int)
    f["device_code_lure"] = text.str.contains(DEVICE_CODE, regex=True).astype(int)
    f["body_len_log"] = np.log1p(df.body.str.len())
    f["short_body_with_attachment"] = ((df.body.str.len() < 80) & (att.str.len() > 0)).astype(int)
    # established = exact trusted partner domain, SPF/DKIM/DMARC pass, no reply-to or return-path mismatch, not new
    f["established_sender"] = ((f.spf_fail == 0) & (f.dkim_missing == 0) & (f.dmarc_fail == 0) & (f.reply_to_mismatch == 0)
                               & (f.return_path_mismatch == 0) & (f.new_domain == 0) & (f.lookalike_dist == 0)).astype(int)
    for c in CONTEXT_TOPICS:
        f[f"{c}_x_unestablished"] = f[c] * (1 - f.established_sender)
    return f[STRUCT].astype(float)


def text_of(df: pd.DataFrame) -> pd.Series:
    return df.subject.fillna("") + " \n " + df.body.fillna("")

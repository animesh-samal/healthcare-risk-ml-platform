"""Synthetic inbound email corpus for a (fictional) health plan, "Lakeshore Health Plan" (lakeshorehp.example).

All organisations, people, domains and messages are invented (.example domains). Each email belongs to a template
FAMILY, so evaluation can hold out whole families (unseen phrasing) instead of near-duplicate templates.

Classes
  benign            claim/prior-auth updates, provider newsletters, clearinghouse reports, IT notices, vendor invoices,
                    legitimate EFT-change confirmations and password resets (hard negatives that share attack wording)
  credential_phish  fake claims-portal / payer-portal login, mailbox-quota, "secure message" and HR-benefits lures
  bec_payment       provider or vendor impersonation asking to change EFT/remittance bank details, invoice redirection,
                    executive wire/gift-card requests (lookalike domains, reply-to mismatch, display-name spoofing)
  malware           HTML-smuggling / ISO / macro attachments posing as remits, faxes, invoices
  callback_phish    "your subscription renews, call to cancel" with a phone number and no link (TOAD)

Novel families, never used for training (test only): see NOVEL_FAMILIES
  quishing          a QR-code image is the only payload ("scan to re-verify MFA"), almost no text or links
  device_code       OAuth device-code phishing: the link is the *real* identity provider device-login page
  polished_vec      vendor email compromise: grammatical, no urgency words, sent from the vendor's real (compromised)
                    mailbox so SPF/DKIM/DMARC pass and the sender is known
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from threats import config as C

ORG = "lakeshorehp.example"
PARTNERS = ["riverbendortho.example", "claimbridge.example", "medsupplyco.example", "paylinehr.example",
            "northpointclinic.example", "summitcardiology.example", "harborimaging.example", "lakeshorehp.example"]
LOOKALIKE = {"riverbendortho.example": ["riverbend-ortho.example", "riverbendorth0.example", "rlverbendortho.example"],
             "claimbridge.example": ["claimbrldge.example", "claim-bridge-portal.example", "claimbridge-secure.example"],
             "medsupplyco.example": ["medsuppllyco.example", "medsupplyco-billing.example"],
             "lakeshorehp.example": ["lakeshorehp-portal.example", "lakesh0rehp.example", "lakeshore-hp.example"],
             "summitcardiology.example": ["summitcardiologyy.example", "summit-cardiology.example"]}
FREEMAIL = ["gmail.example", "outlook.example", "yahoo.example"]
SHORTENERS = ["bit.example", "tinyurl.example"]
FIRST = ["Maria", "James", "Priya", "Chen", "Olivia", "Daniel", "Aisha", "Robert", "Sofia", "Michael", "Grace", "Luis"]
LAST = ["Garcia", "Smith", "Patel", "Wong", "Johnson", "Brown", "Khan", "Miller", "Lopez", "Davis", "Nguyen", "Clark"]
PRACTICES = ["Riverbend Orthopedics", "Northpoint Family Clinic", "Summit Cardiology", "Harbor Imaging Center"]


def R(rng, xs):
    return xs[rng.integers(len(xs))]


def person(rng):
    return f"{R(rng, FIRST)} {R(rng, LAST)}"


def slots(rng):
    return dict(name=person(rng), practice=R(rng, PRACTICES), claim=f"CLM{rng.integers(10**8, 10**9)}",
                amount=f"${rng.integers(800, 95000):,}.{rng.integers(0, 99):02d}", npi=f"1{rng.integers(10**8, 10**9)}",
                date=f"12/{rng.integers(1, 28):02d}/2026", ticket=f"INC{rng.integers(100000, 999999)}",
                phone=f"(8{rng.integers(0, 9)}{rng.integers(0, 9)}) {rng.integers(200, 999)}-{rng.integers(1000, 9999)}",
                pa=f"PA-{rng.integers(100000, 999999)}", member=f"M{rng.integers(10**6, 10**7)}", inv=f"INV-{rng.integers(1000, 99999)}")


def maybe_typos(rng, text, p):
    if rng.random() > p:
        return text
    swaps = [("receive", "recieve"), ("account", "acount"), ("immediately", "immediatly"), ("payment", "paymnet"),
             ("verify", "verfy"), ("your", "you're"), ("please", "pls")]
    for a, b in swaps:
        if rng.random() < .5:
            text = text.replace(a, b)
    return text


# Each family: (label, list of subjects, list of body templates, header profile function)
def hdr_legit(rng, dom=None):
    dom = dom or R(rng, PARTNERS)
    return dict(from_domain=dom, reply_to_domain=dom, return_path_domain=dom, spf="pass", dkim="pass", dmarc="pass",
                domain_age_days=int(rng.integers(900, 7000)), first_time_sender=int(rng.random() < .05))


def hdr_spoof(rng, kind):
    target = R(rng, list(LOOKALIKE))
    if kind == "lookalike":
        dom = R(rng, LOOKALIKE[target])
        auth = R(rng, [("pass", "pass", "pass"), ("pass", "none", "fail"), ("softfail", "none", "fail")])
        return dict(from_domain=dom, reply_to_domain=dom if rng.random() < .6 else R(rng, FREEMAIL), return_path_domain=dom,
                    spf=auth[0], dkim=auth[1], dmarc=auth[2], domain_age_days=int(rng.integers(1, 60)), first_time_sender=1)
    if kind == "freemail":
        dom = R(rng, FREEMAIL)
        return dict(from_domain=dom, reply_to_domain=dom, return_path_domain=dom, spf="pass", dkim="pass", dmarc="pass",
                    domain_age_days=int(rng.integers(5000, 9000)), first_time_sender=int(rng.random() < .85))
    if kind == "spoof_display":  # From says partner, envelope from elsewhere
        return dict(from_domain=target, reply_to_domain=R(rng, FREEMAIL + [R(rng, LOOKALIKE[target])]),
                    return_path_domain=f"mail{rng.integers(1, 99)}.bulk-sender.example", spf="fail", dkim="none", dmarc="fail",
                    domain_age_days=int(rng.integers(900, 7000)), first_time_sender=0)
    if kind == "compromised":  # real partner mailbox taken over: everything passes
        return hdr_legit(rng, target) | dict(first_time_sender=0)
    raise ValueError(kind)


FAMILIES = {
    # ---------------- benign ----------------
    "b_claim_status": ("benign", ["Claim {claim} status update", "Your claim {claim} has been processed"],
        ["Hello {name},\nClaim {claim} for member {member} was processed on {date}. Allowed amount {amount}. "
         "View the remittance in the provider portal at https://portal.{org}/remits.\nThank you,\nProvider Services"]),
    "b_prior_auth": ("benign", ["Prior authorization {pa} decision", "PA {pa}: additional information requested"],
        ["Dear {practice},\nPrior authorization {pa} for member {member} has been reviewed. Please log in to the provider "
         "portal to see the determination letter. Reference NPI {npi}.\nUtilization Management"]),
    "b_newsletter": ("benign", ["Provider newsletter: December updates", "Network bulletin: coding changes for 2027"],
        ["This month: updated telehealth policy, reminders on timely filing, and a webinar on risk adjustment "
         "documentation. Read more at https://www.{org}/providers/news. To unsubscribe, update your preferences."]),
    "b_clearinghouse": ("benign", ["835 ERA batch available", "Daily 277CA acknowledgment report"],
        ["Your electronic remittance batch for {date} is ready. {amount} across 42 claims. Download it from "
         "https://app.claimbridge.example/era. This is an automated message from ClaimBridge."]),
    "b_it_notice": ("benign", ["Scheduled maintenance this weekend", "Ticket {ticket} resolved"],
        ["Hi {name},\nThe EHR will be unavailable Saturday 1-3 AM for maintenance. Ticket {ticket} has been resolved. "
         "No action is needed.\nIT Service Desk"]),
    "b_vendor_invoice": ("benign", ["Invoice {inv} from MedSupplyCo", "Statement for November"],
        ["Attached is invoice {inv} for {amount}, due in 30 days to the account on file. Questions: ar@medsupplyco.example."]),
    "b_eft_confirm": ("benign", ["Confirmation: EFT enrollment change", "Your payment details were updated"],
        ["We received an EFT enrollment change for NPI {npi} submitted through the secure provider portal on {date}. "
         "If you did not make this change, call Provider Services at the number on our website. No reply is needed."]),
    "b_password_reset": ("benign", ["Password reset requested", "Your password was changed"],
        ["A password reset was requested for your Lakeshore account. If this was you, use the link in the portal. "
         "If not, contact the IT Service Desk, ticket {ticket}."]),
    "b_colleague": ("benign", ["Re: care plan for {member}", "Notes from today's huddle", "Lunch on Friday?"],
        ["Thanks {name}, I updated the care plan for {member} and scheduled a follow up call for {date}. Let me know if "
         "the pharmacy review is done.", "Agenda attached for tomorrow. We will cover readmission outreach and the "
         "new high-risk list."]),
    "b_member_inquiry": ("benign", ["Question about my bill", "Need help with my claim", "ID card not received"],
        ["Hi, I got a bill from {practice} for {amount} and I thought my plan covered it. My member ID is {member}. "
         "Can someone call me at {phone}? Thank you, {name}", "Hello, I still have not received my new ID card. "
         "Please send it again. {name}"]),
    "b_webinar": ("benign", ["Invitation: value-based care webinar", "Register: HEDIS documentation workshop"],
        ["Join us on {date} for a 45 minute session on value-based contracts. Register here: "
         "https://events.healthforum-online.example/register?e={ticket}. Seats are limited."]),
    "b_saas_vendor": ("benign", ["Your trial workspace is ready", "Weekly usage summary"],
        ["Welcome to CareNotes. Your workspace is ready. Sign in at https://app.carenotes-saas.example to invite your "
         "team. Your trial expires in 14 days."]),
    "b_esign": ("benign", ["Please sign: provider agreement amendment", "Completed: network participation agreement"],
        ["{name} sent you a document to review and sign: Amendment 3 to the participation agreement. Review it in "
         "the contracting portal at https://contracts.{org}/sign/{ticket}."]),
    # ---------------- credential phishing ----------------
    "p_portal_login": ("credential_phish", ["Action required: verify your provider portal access", "Your claims portal account will be suspended"],
        ["Dear Provider,\nWe detected unusual activity on your claims portal account. To avoid suspension of payments, "
         "verify your account within 24 hours: {url}\nFailure to verify will delay reimbursement for claim {claim}."]),
    "p_mailbox_quota": ("credential_phish", ["Mailbox storage full", "Email quota exceeded - messages on hold"],
        ["Your mailbox has exceeded its storage limit. Incoming messages are on hold. Sign in to restore delivery "
         "immediately: {url}\nIT Help Desk"]),
    "p_secure_message": ("credential_phish", ["You have a new secure message", "Encrypted document shared with you"],
        ["{name} shared a secure document with you: 'Remittance_{claim}.pdf'. Open the secure message center to view it: {url}"]),
    "p_esign": ("credential_phish", ["Document ready for signature", "Please DocuSign: amended fee schedule"],
        ["{name} sent you 'Fee_Schedule_2027.pdf' to sign. Review and sign before the end of day: {url}"]),
    "p_benefits": ("credential_phish", ["Open enrollment: confirm your 2027 benefits", "Payroll update needed"],
        ["Your 2027 benefits elections are incomplete. Log in with your network credentials to confirm before Friday "
         "or you will lose coverage: {url}"]),
    # ---------------- BEC / payment redirection ----------------
    "e_eft_change": ("bec_payment", ["Updated banking information", "Change of remittance account", "New EFT details for {practice}"],
        ["Hello,\nThis is {name} from {practice} billing. We have changed banks and need all future payments sent to our "
         "new account. Please update our EFT information before the next payment cycle. I have attached the new "
         "details. Kindly confirm once done.\nRegards,\n{name}"]),
    "e_invoice_redirect": ("bec_payment", ["Overdue invoice {inv}", "Re: payment for invoice {inv}"],
        ["Hi,\nInvoice {inv} for {amount} is overdue. Due to an audit our usual account is on hold, please remit to the "
         "new account below today and send me the confirmation. This is urgent."]),
    "e_exec_wire": ("bec_payment", ["Quick favor", "Are you at your desk?", "Confidential request"],
        ["I'm in a meeting and can't talk. I need you to process a wire of {amount} to a new vendor today. Keep this "
         "confidential, I will explain later. Reply with your cell number.", "Can you buy 5 gift cards for a staff "
         "appreciation surprise? I'll reimburse you. Send me the codes asap."]),
    "e_payroll_divert": ("bec_payment", ["Direct deposit change", "Update my payroll account"],
        ["Hi HR, I changed banks. Please update my direct deposit to the new account before this payroll. Thanks, {name}"]),
    # ---------------- malware ----------------
    "m_remit_html": ("malware", ["Remittance advice {claim}", "Payment remittance attached"],
        ["Please find attached remittance advice for {amount}. Open the attachment to view the payment details."]),
    "m_fax": ("malware", ["New fax received (3 pages)", "eFax message from {phone}"],
        ["You have received a 3 page fax. The document is attached. Enable content to view."]),
    "m_invoice_iso": ("malware", ["Invoice {inv} documents", "Medical records request {claim}"],
        ["Attached are the requested documents. Password for the archive: 4821."]),
    # ---------------- callback phishing ----------------
    "c_subscription": ("callback_phish", ["Your subscription renewal of {amount}", "Order confirmation #{ticket}"],
        ["Thank you for renewing your annual protection plan. {amount} will be charged today. If you did not authorize "
         "this, call our billing department at {phone} within 24 hours to cancel."]),
    "c_coding_audit": ("callback_phish", ["Billing audit notice for NPI {npi}", "Overpayment recovery notice"],
        ["Our records show an overpayment of {amount} on claims for NPI {npi}. To avoid offset of future payments, "
         "call the recovery unit at {phone} with your banking details ready."]),
    # ---------------- novel (test only) ----------------
    "n_quishing": ("credential_phish", ["MFA re-enrollment required", "Security update for your account"],
        ["Scan the code below with your phone to keep access.", "Scan to continue."]),
    "n_device_code": ("credential_phish", ["Shared file: Q4 utilization report", "Document awaiting your review"],
        ["{name} shared a file with you. To open it, go to https://microsoft.com/devicelogin and enter the code "
         "{code}. The code expires in 15 minutes."]),
    "n_polished_vec": ("bec_payment", ["Banking update for upcoming remittances", "Remittance details for {practice}"],
        ["Good afternoon,\nAs part of our year-end treasury consolidation, {practice} is moving its operating account. "
         "Starting with the next remittance cycle, please direct payments to the account listed in the attached "
         "letter on our letterhead. Our controller, {name}, is copied for reference. Thank you for your continued "
         "partnership.\nBest regards,\n{name}\nRevenue Cycle Manager"]),
}
NOVEL_FAMILIES = ["n_quishing", "n_device_code", "n_polished_vec"]
WEIGHTS = {"benign": 0.72, "credential_phish": 0.10, "bec_payment": 0.08, "malware": 0.06, "callback_phish": 0.04}


def make_email(rng, fam):
    label, subjects, bodies = FAMILIES[fam]
    s = slots(rng) | dict(org=ORG, code="".join(R(rng, list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")) for _ in range(8)))
    url, attach = "", []
    if label == "benign":
        dom = {"b_clearinghouse": "claimbridge.example", "b_vendor_invoice": "medsupplyco.example"}.get(fam, ORG)
        if fam in ("b_colleague",):
            dom = R(rng, PARTNERS)
        h = hdr_legit(rng, dom)
        if fam == "b_member_inquiry":  # members write from personal mail: freemail, first-time sender
            h |= dict(from_domain=R(rng, FREEMAIL), reply_to_domain="", first_time_sender=int(rng.random() < .8),
                      domain_age_days=int(rng.integers(5000, 9000)))
            h["reply_to_domain"] = h["return_path_domain"] = h["from_domain"]
        if fam in ("b_webinar", "b_saas_vendor"):  # legit but unfamiliar senders with young domains
            d = "healthforum-online.example" if fam == "b_webinar" else "carenotes-saas.example"
            h |= dict(from_domain=d, reply_to_domain=d, return_path_domain=d, first_time_sender=int(rng.random() < .7),
                      domain_age_days=int(rng.integers(20, 400)))
        if fam == "b_vendor_invoice": attach = ["invoice.pdf"]
        if fam == "b_colleague" and rng.random() < .3: attach = [R(rng, ["agenda.docx", "careplan.pdf", "outreach.xlsx"])]
        if rng.random() < .03:  # legit but sloppy: a partner with broken DKIM
            h |= dict(dkim="none", dmarc="fail")
    elif fam == "n_polished_vec":
        h = hdr_spoof(rng, "compromised"); attach = ["remittance_letter.pdf"]
    elif fam == "n_device_code":
        h = hdr_spoof(rng, R(rng, ["compromised", "freemail"]))
    elif fam == "n_quishing":
        h = hdr_spoof(rng, R(rng, ["lookalike", "spoof_display"])); attach = ["qr_code.png"]
    else:
        h = hdr_spoof(rng, R(rng, ["lookalike", "freemail", "spoof_display", "lookalike"]))
        if label == "credential_phish":
            dom = R(rng, [h["from_domain"], f"secure-{rng.integers(100, 999)}.portal-verify.example", R(rng, SHORTENERS),
                          f"{rng.integers(11, 220)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}",
                          "xn--lakeshre-6za.example"])
            url = f"https://{dom}/login?id={rng.integers(10**6, 10**7)}"
        if label == "malware":
            attach = [R(rng, ["Remittance_{}.html", "fax_{}.htm", "Invoice_{}.iso", "records_{}.zip", "remit_{}.docm"]).format(rng.integers(1000, 9999))]
        if label == "bec_payment" and rng.random() < .5:
            attach = ["new_bank_details.pdf"]
    s["url"] = url
    subject = R(rng, subjects).format(**s)
    body = R(rng, bodies).format(**s)
    if label in ("credential_phish", "bec_payment", "malware", "callback_phish") and fam not in NOVEL_FAMILIES:
        body = maybe_typos(rng, body, 0.35)
    urls = [w.rstrip(".,") for w in body.split() if w.startswith("http")]
    display = s["name"] if label != "benign" or fam in ("b_colleague", "b_member_inquiry") else R(rng, ["Provider Services", "Lakeshore Health Plan", "ClaimBridge", "IT Service Desk", "MedSupplyCo AR"])
    if h["from_domain"] in FREEMAIL and label == "bec_payment" and rng.random() < .6:
        display = R(rng, ["CEO Office", "Dr. " + person(rng), s["practice"] + " Billing"])
    return dict(family=fam, label=label, novel=fam in NOVEL_FAMILIES, from_display=display,
                from_addr=f"{s['name'].split()[0].lower()}@{h['from_domain']}", subject=subject, body=body,
                urls=" ".join(urls), attachments=" ".join(attach), **h)


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fam_by_label = {}
    for f, (lab, _, _) in FAMILIES.items():
        if f not in NOVEL_FAMILIES:
            fam_by_label.setdefault(lab, []).append(f)
    labels = list(WEIGHTS)
    rows = []
    for _ in range(n):
        lab = labels[rng.choice(len(labels), p=list(WEIGHTS.values()))]
        rows.append(make_email(rng, R(rng, fam_by_label[lab])))
    for fam in NOVEL_FAMILIES:  # 150 each, test only
        rows += [make_email(rng, fam) for _ in range(150)]
    df = pd.DataFrame(rows)
    df.insert(0, "email_id", [f"EM{i:06d}" for i in range(len(df))])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    df = generate(a.n, a.seed)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.EMAILS_PATH, index=False)
    print(df.groupby(["label", "novel"]).size().to_string())


if __name__ == "__main__":
    main()

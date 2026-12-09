# Email threat detection for a health plan: research notes and what this module implements

Written 2026-12-07. Sources are listed at the end; vendor reports are marketing-adjacent, so treat their numbers as
directional. Everything in the corpus is synthetic (`generate_emails.py`), built to mirror the patterns below.

## 1. What is hitting healthcare inboxes now

| Threat | How it works in a payer/provider setting | Why classic filters miss it |
|---|---|---|
| **Payment redirection / vendor email compromise (VEC)** | A provider, clearinghouse or supplier "changes banks" and asks for EFT/remittance details to be updated; HHS-OIG (2025) reports Medicare/Medicaid provider payments at risk of diversion through EFT-change fraud, and the FBI/IC3 has warned about attacks on healthcare payment processors and help desks | No link or payload; often sent from a real, compromised vendor mailbox, so SPF/DKIM/DMARC pass |
| **Credential phishing to portals and M365** | Fake claims-portal, "secure message", e-signature and mailbox-quota lures | Fresh domains and shorteners rotate faster than blocklists |
| **OAuth device-code phishing** | The victim is sent to the identity provider's *real* device-login page and enters an attacker's code, granting tokens without a password or MFA prompt; reported as one of the fastest-growing techniques of 2026 | The only URL is legitimate, so URL reputation is useless |
| **QR-code phishing (quishing)** | A QR image is the only payload ("re-enroll MFA"); the phone that scans it is outside corporate controls | No clickable link, little text for NLP |
| **Callback phishing / TOAD and vishing** | "Your renewal of $X will be charged, call to cancel", or an "overpayment recovery" notice with a phone number | No URL or attachment; the attack continues by phone |
| **HTML smuggling, ISO/ZIP, macro attachments** | Fake remits, faxes and medical-records requests | Payload assembled in the browser, or inside containers that skip scanning |
| **AI-written BEC** | Grammatical, calm, context-aware text without the classic typos or urgency words | Lexical "urgency" features and typo signals stop working |

## 2. Detection ideas, and which ones this module implements

Implemented (`features.py`, `model.py`):
1. **Authentication and alignment:** SPF/DKIM/DMARC result, reply-to and return-path vs From mismatch.
2. **Lookalike-domain distance:** edit distance to trusted partner domains after normalising hyphens and suffixes
   (`riverbend-ortho`, `lakesh0rehp`, `claimbridge-secure`).
3. **Sender reputation:** domain age, first-time sender, freemail sender, executive or billing words in the display name.
4. **URL signals:** IP-literal hosts, shorteners, punycode, off-domain links, link count.
5. **Attachment risk:** HTML/ISO/macro extensions, image-only attachments with a very short body (quishing shape).
6. **Intent lexicons:** payment-change, credential and urgency terms (typo-tolerant), phone number with no URL (callback),
   device-code wording.
7. **Text model:** word and character n-gram TF-IDF, so misspellings like "verfy acount" still match.
8. **Explanations:** per-email top contributing features for the analyst (`score_email.py`).

Researched but not implemented (next steps):
- **Behavioural baselines per sender-recipient pair** (first time this vendor has written to AP, first bank-change
  request in the history of the relationship). This is the strongest VEC signal and needs real mail-flow history.
- **Payment-change workflow control:** any request to change remittance details triggers out-of-band verification
  against the phone number on file. This is a process control, and it beats any classifier for VEC.
- **QR decoding and URL detonation:** decode QR images (e.g. `zbar`) and pass the URL through the same URL features and a sandbox.
- **Device-code flow monitoring in the identity provider:** alert on device-code grants for users who never use them.
  This catches the attack at the token, not the email.
- **LLM-based intent classifiers** (does this email ask to change payment details, enter credentials or call a number?)
  as a second opinion on the hard cases, evaluated with the same held-out-family protocol.
- **Graph signals:** the same reply-to address or bank account across many senders, joined to the portal event graph
  in `threats/` (bank accounts shared by several providers are already a fraud-ring signal there).

## 3. What the evaluation shows (synthetic, see `outputs/email_eval.md`)

- **Random split:** near-perfect scores, because the same templates appear in train and test. This number is not a claim.
- **Held-out template families** (5 random draws): attack recall stays at 1.0, but legitimate mail of a *kind the model
  has never seen* (for example EFT-change confirmations from the plan itself) is flagged 25-56% of the time. New
  legitimate mail types are the main false-positive risk, so production needs sender allow-baselining and analyst feedback.
- **Novel attacks never trained on** (quishing, device-code, polished VEC): caught here because the synthetic versions
  still carry header or lexical signals (image-only attachment, freemail sender, payment words). In real traffic,
  polished VEC from a genuinely compromised vendor has none of these, and the behavioural and workflow controls above
  are what would catch it.

## Sources
- [HHS-OIG: Medicare and Medicaid payments to providers are at risk of diversion through EFT fraud schemes (2025)](https://oig.hhs.gov/reports/all/2025/medicare-and-medicaid-payments-to-providers-are-at-risk-of-diversion-through-electronic-funds-transfer-fraud-schemes)
- [FBI IC3 private industry notification on healthcare payment processors](https://www.ic3.gov/CSA/2022/220914-2.pdf), [SecurityWeek coverage](https://www.securityweek.com/fbi-warns-cyberattacks-targeting-healthcare-payment-processors/amp/)
- [SecurityWeek: healthcare IT help desks targeted in payment hijacking attacks](https://www.securityweek.com/healthcare-it-help-desk-employees-targeted-in-payment-hijacking-attacks/amp/)
- [Dark Reading: device code phishing up sharply in 2026; vishing doubles](https://darkreading.com/cybersecurity-analytics/device-code-phishing-vishing-doubles)
- [Trend Micro research: device code phishing (2026)](https://trendmicro.com/en_us/research/26/g/device-code-phishing.html), [Okta: device code phishing](https://www.okta.com/en-gb/blog/threat-intelligence/device-code-phishing--it-s-phishing-with-dynamite/)
- [Proofpoint: 2026 healthcare cybersecurity research](https://www.proofpoint.com/us/threat-reference/healthcare-cybersecurity-trends)
- [Abnormal: email security for healthcare, top threats in 2026](https://abnormal.ai/blog/ai-email-security-for-healthcare)
- [Paubox: how vendor email compromise targets healthcare organizations](https://www.paubox.com/blog/how-vendor-email-compromise-targets-healthcare-organizations)

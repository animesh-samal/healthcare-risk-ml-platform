"""Email threat features: lookalike domains, header authentication, URL and attachment signals."""
import pandas as pd
import pytest

from threats.email_threats.features import STRUCT, lookalike_distance, structured


def email(**kw):
    base = dict(from_display="Claims Team", from_addr="ops@claimbridge.example", subject="Weekly claim status",
                body="Hi, attached is this week's claim status summary. Thanks.", urls="", attachments="",
                from_domain="claimbridge.example", reply_to_domain="claimbridge.example",
                return_path_domain="claimbridge.example", spf="pass", dkim="pass", dmarc="pass",
                domain_age_days=3000, first_time_sender=0)
    return base | kw


@pytest.mark.parametrize("domain,expected", [
    ("claimbridge.example", 0.0),             # the real partner
    ("claimbrigde.example", 2.0),             # swapped letters
    ("claim-bridge.example", 1.0),            # hyphen trick: same name once normalised, but not the trusted domain
    ("lakeshorehp-portal.example", 1.0),      # trusted name embedded in a longer domain
    ("totallyunrelated.example", 10.0),
])
def test_lookalike_distance(domain, expected):
    assert lookalike_distance(domain) == expected


def test_structured_features_on_clean_and_phishing_email():
    df = pd.DataFrame([
        email(),
        email(from_addr="it@lakeshorehp-portal.example", from_domain="lakeshorehp-portal.example",
              reply_to_domain="gmail.example", return_path_domain="bulkmailer.example", spf="fail", dkim="none",
              dmarc="fail", domain_age_days=6, first_time_sender=1, subject="URGENT: verify your password today",
              body="Your mailbox will be suspended. Sign in within 24 hours to avoid losing access.",
              urls="http://185.10.10.10/login https://bit.example/x", attachments="invoice.html"),
    ])
    f = structured(df)
    assert list(f.columns) == STRUCT
    clean, phish = f.iloc[0], f.iloc[1]
    for col in ("spf_fail", "dkim_missing", "dmarc_fail", "reply_to_mismatch", "return_path_mismatch", "new_domain",
                "first_time_sender", "url_ip_literal", "url_shortener", "url_off_domain"):
        assert clean[col] == 0 and phish[col] == 1, col
    assert phish.attach_risk == 3 and clean.attach_risk == 0
    assert phish.n_urgency >= 3 and phish.n_creds >= 2
    assert clean.from_trusted == 1 and phish.from_trusted == 0


def test_callback_phish_phone_without_link():
    f = structured(pd.DataFrame([email(body="Your subscription renews for $499. To cancel call (555) 201-3344.")]))
    assert f.iloc[0].has_phone == 1 and f.iloc[0].phone_no_url == 1


def test_sender_context_separates_routine_payment_mail_from_lookalike():
    """Payment wording from an authenticated partner is routine; the same words from a lookalike domain are not."""
    body = "Your EFT remittance for this cycle has been sent to the bank account on file."
    df = pd.DataFrame([
        email(body=body),
        email(body=body, from_addr="ar@claimbrigde.example", from_domain="claimbrigde.example",
              reply_to_domain="claimbrigde.example", return_path_domain="claimbrigde.example", domain_age_days=20),
    ])
    f = structured(df)
    assert f.n_payment.iloc[0] == f.n_payment.iloc[1] > 0
    assert f.established_sender.tolist() == [1, 0]
    assert f.n_payment_x_unestablished.tolist() == [0, f.n_payment.iloc[1]]

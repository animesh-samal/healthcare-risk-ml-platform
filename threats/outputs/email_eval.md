# Email threat classifier evaluation (synthetic corpus)

Threshold: 1% benign false-positive rate on a validation fold, applied unchanged to each test set.

| set                           |    n |   n_malicious |   auprc |   recall_malicious |   benign_fpr |   macro_f1 |   auprc_sd |   recall_malicious_sd |   benign_fpr_sd |   macro_f1_sd |
|:------------------------------|-----:|--------------:|--------:|-------------------:|-------------:|-----------:|-----------:|----------------------:|----------------:|--------------:|
| random_split                  | 4000 |          1141 |  1      |                  1 |       0.0154 |     0.985  |   nan      |                   nan |        nan      |      nan      |
| family_held_out_mean_of_5     | 6026 |          1619 |  0.9809 |                  1 |       0.3682 |     0.7787 |     0.0426 |                     0 |          0.1558 |        0.0683 |
| novel_attacks                 | 2595 |           450 |  1      |                  1 |       0.0103 |   nan      |   nan      |                   nan |        nan      |      nan      |
| random_split_lgbm_struct_only | 4000 |          1141 |  1      |                  1 |       0.0154 |   nan      |   nan      |                   nan |        nan      |      nan      |

Family-held-out runs (held-out families, benign FPR, malicious recall):

- b_eft_confirm, b_claim_status, b_colleague, b_password_reset, p_mailbox_quota, e_eft_change, m_fax, c_coding_audit: FPR 0.561, recall 1.000
- b_eft_confirm, b_member_inquiry, b_it_notice, b_esign, p_benefits, e_eft_change, m_invoice_iso, c_coding_audit: FPR 0.514, recall 1.000
- b_webinar, b_password_reset, b_it_notice, b_vendor_invoice, p_portal_login, e_payroll_divert, m_remit_html, c_subscription: FPR 0.249, recall 1.000
- b_eft_confirm, b_colleague, b_password_reset, b_newsletter, p_secure_message, e_eft_change, m_fax, c_subscription: FPR 0.261, recall 1.000
- b_esign, b_eft_confirm, b_clearinghouse, b_prior_auth, p_mailbox_quota, e_eft_change, m_invoice_iso, c_coding_audit: FPR 0.255, recall 1.000

## Per class, random split

|                  |   precision |   recall |   f1-score |   support |
|:-----------------|------------:|---------:|-----------:|----------:|
| benign           |       1     |    0.985 |      0.992 |      2859 |
| credential_phish |       0.952 |    1     |      0.975 |       413 |
| bec_payment      |       0.949 |    1     |      0.974 |       332 |
| malware          |       1     |    1     |      1     |       242 |
| callback_phish   |       0.969 |    1     |      0.984 |       154 |

## Per class, family held out (first draw)

|                  |   precision |   recall |   f1-score |   support |
|:-----------------|------------:|---------:|-----------:|----------:|
| benign           |       1     |    0.439 |      0.61  |      4431 |
| credential_phish |       0.887 |    1     |      0.94  |       407 |
| bec_payment      |       0.158 |    1     |      0.273 |       422 |
| malware          |       1     |    1     |      1     |       411 |
| callback_phish   |       0.671 |    1     |      0.803 |       378 |

## Novel attacks: share caught (TF-IDF + headers champion vs LightGBM on headers only)

|                |   champion |   lgbm_struct_only |
|:---------------|-----------:|-------------------:|
| n_device_code  |          1 |               0.48 |
| n_polished_vec |          1 |               1    |
| n_quishing     |          1 |               1    |

# Email threat classifier evaluation (synthetic corpus)

Threshold: 1% benign false-positive rate on a validation fold, applied unchanged to each test set.

| set                           |    n |   n_malicious |   auprc |   recall_malicious |   benign_fpr |   macro_f1 |   auprc_sd |   recall_malicious_sd |   benign_fpr_sd |   macro_f1_sd |
|:------------------------------|-----:|--------------:|--------:|-------------------:|-------------:|-----------:|-----------:|----------------------:|----------------:|--------------:|
| random_split                  | 4000 |          1141 |  1      |             1      |       0.0168 |     0.9858 |   nan      |                   nan |        nan      |      nan      |
| family_held_out_mean_of_5     | 6026 |          1619 |  0.9992 |             1      |       0.0637 |     0.9222 |     0.0016 |                     0 |          0.1141 |        0.0874 |
| novel_attacks                 | 2595 |           450 |  0.7689 |             0.5111 |       0.0103 |   nan      |   nan      |                   nan |        nan      |      nan      |
| random_split_lgbm_struct_only | 4000 |          1141 |  1      |             1      |       0.0129 |   nan      |   nan      |                   nan |        nan      |      nan      |

Family-held-out runs (held-out families, benign FPR, malicious recall):

- b_eft_confirm, b_claim_status, b_colleague, b_password_reset, p_mailbox_quota, e_eft_change, m_fax, c_coding_audit: FPR 0.026, recall 1.000
- b_eft_confirm, b_member_inquiry, b_it_notice, b_esign, p_benefits, e_eft_change, m_invoice_iso, c_coding_audit: FPR 0.267, recall 1.000
- b_webinar, b_password_reset, b_it_notice, b_vendor_invoice, p_portal_login, e_payroll_divert, m_remit_html, c_subscription: FPR 0.007, recall 1.000
- b_eft_confirm, b_colleague, b_password_reset, b_newsletter, p_secure_message, e_eft_change, m_fax, c_subscription: FPR 0.011, recall 1.000
- b_esign, b_eft_confirm, b_clearinghouse, b_prior_auth, p_mailbox_quota, e_eft_change, m_invoice_iso, c_coding_audit: FPR 0.008, recall 1.000

## Per class, random split

|                  |   precision |   recall |   f1-score |   support |
|:-----------------|------------:|---------:|-----------:|----------:|
| benign           |       1     |    0.983 |      0.992 |      2859 |
| credential_phish |       0.941 |    1     |      0.969 |       413 |
| bec_payment      |       0.938 |    1     |      0.968 |       332 |
| malware          |       1     |    1     |      1     |       242 |
| callback_phish   |       1     |    1     |      1     |       154 |

## Per class, family held out (first draw)

|                  |   precision |   recall |   f1-score |   support |
|:-----------------|------------:|---------:|-----------:|----------:|
| benign           |       1     |    0.974 |      0.987 |      4431 |
| credential_phish |       0.931 |    1     |      0.964 |       407 |
| bec_payment      |       0.834 |    1     |      0.909 |       422 |
| malware          |       1     |    1     |      1     |       411 |
| callback_phish   |       1     |    1     |      1     |       378 |

## Novel attacks: share caught (TF-IDF + headers champion vs LightGBM on headers only)

|                |   champion |   lgbm_struct_only |
|:---------------|-----------:|-------------------:|
| n_device_code  |      0.533 |               0.48 |
| n_polished_vec |      0     |               0    |
| n_quishing     |      1     |               1    |

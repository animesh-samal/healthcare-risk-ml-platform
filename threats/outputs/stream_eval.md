# Event threat detection: test-window evaluation (days 10-13, synthetic)

Test events: 229,723 (12,880 attack). Thresholds: classifier p_attack >= 0.015 (validation precision >= 0.95); Isolation Forest top 0.2% of training scores.

## Event level

|                    |       value |
|:-------------------|------------:|
| n_events           | 229723      |
| n_attack_events    |  12880      |
| clf_auprc          |      0.9835 |
| clf_auroc          |      0.9989 |
| iforest_auprc      |      0.9564 |
| iforest_auroc      |      0.9953 |
| rules_precision    |      0.9894 |
| rules_recall       |      0.5149 |
| clf_precision      |      0.9648 |
| clf_recall         |      0.8825 |
| iforest_precision  |      1      |
| iforest_recall     |      0.0574 |
| combined_precision |      0.9593 |
| combined_recall    |      0.8825 |

## Recall by attack type (residential_proxy_stuffing was never seen in training)

| label                      |   events |   rule_recall |   clf_recall |   anomaly_recall |   alert_recall |
|:---------------------------|---------:|--------------:|-------------:|-----------------:|---------------:|
| account_takeover           |      178 |         0.68  |        1     |            0.09  |          1     |
| credential_stuffing        |     7062 |         0.642 |        1     |            0.043 |          1     |
| fraud_ring_billing         |      322 |         0.537 |        1     |            0.463 |          1     |
| insider_snooping           |      266 |         0.801 |        0.898 |            0     |          0.898 |
| password_spray             |     2052 |         0.772 |        1     |            0.131 |          1     |
| residential_proxy_stuffing |     3000 |         0.001 |        0.505 |            0     |          0.505 |

## Campaign level (time to first alert)

| attack_type                |   campaigns |   detected |   median_min_to_detect |   max_min_to_detect |
|:---------------------------|------------:|-----------:|-----------------------:|--------------------:|
| account_takeover           |          15 |         15 |                   0    |                0    |
| credential_stuffing        |           3 |          3 |                   0.04 |                0.06 |
| fraud_ring_billing         |           2 |          2 |                   0    |                0    |
| insider_snooping           |           2 |          2 |                   0.25 |                0.5  |
| password_spray             |           2 |          2 |                   0    |                0    |
| residential_proxy_stuffing |           2 |          2 |                   0.09 |                0.17 |

## Analyst view: alerts after 15-minute de-duplication per (type, entity)

|                      |    value |
|:---------------------|---------:|
| alerts               | 2267     |
| alerts_true          | 1846     |
| alerts_false         |  421     |
| days                 |    4     |
| alert_precision      |    0.814 |
| false_alerts_per_day |  105.1   |

False alerts by source: {'classifier': 356, 'rule': 65}

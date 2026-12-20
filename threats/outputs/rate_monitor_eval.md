# RateMonitor: tuned on days 1-9, measured once on days 10-13

Grid of 180 settings; 148 raised no alert on a non-attack bucket during tuning. Chosen: {'bucket_min': 1, 'z': 5.0, 'alpha': 0.005, 'min_count': 5} (6/8 tuning campaigns flagged, median 1.15 min to first alert).

Test window: 101 window alerts, 1 on buckets with no attack traffic. 6/7 login-attack campaigns flagged; novel residential-proxy campaigns flagged 2/2.

| campaign_id                     | attack_type                |   events |   minutes | detected   |   minutes_to_alert |   buckets_flagged |
|:--------------------------------|:---------------------------|---------:|----------:|:-----------|-------------------:|------------------:|
| C048_credential_stuffing        | credential_stuffing        |     1419 |      21.4 | True       |                0.9 |                21 |
| C055_residential_proxy_stuffing | residential_proxy_stuffing |     1500 |     179.7 | True       |                4.5 |                12 |
| C056_credential_stuffing        | credential_stuffing        |     3996 |      43.3 | True       |                1.1 |                41 |
| C057_password_spray             | password_spray             |      886 |     253.4 | False      |              nan   |                 0 |
| C064_password_spray             | password_spray             |     1166 |     315.2 | True       |              280.2 |                 1 |
| C067_residential_proxy_stuffing | residential_proxy_stuffing |     1500 |     179.8 | True       |                6.5 |                 1 |
| C068_credential_stuffing        | credential_stuffing        |     1647 |      25.1 | True       |                1.2 |                24 |

For comparison, the earlier hand-picked setting {'bucket_min': 5, 'z': 5.0, 'alpha': 0.01, 'min_count': 10} flags 6/8 tuning campaigns and 5/7 test campaigns, with 0 false test window alerts.

## Ten best admissible settings during tuning

|   bucket_min |   z |   alpha |   min_count |   false_alerts |   campaigns |   detected |   median_minutes |
|-------------:|----:|--------:|------------:|---------------:|------------:|-----------:|-----------------:|
|            1 |   5 |   0.005 |           5 |              0 |           8 |          6 |             1.15 |
|            1 |   5 |   0.01  |           5 |              0 |           8 |          6 |             1.15 |
|            1 |   5 |   0.03  |           5 |              0 |           8 |          6 |             1.15 |
|            1 |   8 |   0.005 |           5 |              0 |           8 |          6 |             1.4  |
|            1 |   8 |   0.005 |          10 |              0 |           8 |          6 |             1.4  |
|            1 |   8 |   0.01  |           5 |              0 |           8 |          6 |             1.4  |
|            1 |   8 |   0.01  |          10 |              0 |           8 |          6 |             1.4  |
|            1 |   6 |   0.005 |           5 |              0 |           8 |          6 |             1.4  |
|            1 |   6 |   0.005 |          10 |              0 |           8 |          6 |             1.4  |
|            1 |   6 |   0.01  |           5 |              0 |           8 |          6 |             1.4  |

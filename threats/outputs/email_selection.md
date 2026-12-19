# Email model selection (leave-family-out CV inside the training families)

Choice made on `inner_recall_at_1pct_fpr` only (out-of-family predictions on training families). The `outer_*` columns are the held-out families of train_email.py: reported, **not used to choose**.

| candidate                           |   inner_recall_at_1pct_fpr |   outer_benign_fpr (not used to choose) |   outer_benign_fpr_sd (not used to choose) |   outer_recall (not used to choose) |
|:------------------------------------|---------------------------:|----------------------------------------:|-------------------------------------------:|------------------------------------:|
| previous (C=0.5, no sender context) |                      0.52  |                                   0.368 |                                      0.156 |                                   1 |
| C=0.05, no sender context           |                      0.676 |                                   0.167 |                                      0.184 |                                   1 |
| C=0.5 + sender context              |                      0.673 |                                   0.133 |                                      0.17  |                                   1 |
| C=0.05 + sender context             |                      0.733 |                                   0.064 |                                      0.114 |                                   1 |

Best on inner CV: **C=0.05 + sender context**. Not shipped as the champion: it misses polished vendor-compromise email (see threats/README.md).

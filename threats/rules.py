"""High-precision detection rules (signatures) over the streaming features. Vectorised: works on one micro-batch or
the whole offline table. Thresholds are hand-set from threat knowledge, not tuned on the test window."""
from __future__ import annotations

import numpy as np
import pandas as pd

from threats.features import EVENT_TYPES

LOGIN, CLAIM, BANK = EVENT_TYPES.index("login"), EVENT_TYPES.index("claim_submit"), EVENT_TYPES.index("change_bank_account")
PHI, EXPORT = EVENT_TYPES.index("view_phi_record"), EVENT_TYPES.index("export_report")
SENS = [EVENT_TYPES.index(x) for x in ("change_bank_account", "update_address", "download_eob")]

RULES = {
    # rule id: (attack type it indicates, description)
    "R1_ip_fail_burst": ("credential_stuffing", ">=15 failed logins and >=8 usernames from one IP in 5 min"),
    "R2_spray": ("password_spray", ">=40 usernames tried from one IP in 1 h with about one failure per username"),
    "R3_new_ctx_sensitive": ("account_takeover", "bank/address change or EOB download in a session that began from a "
                                                 "new device plus a new country/network, or impossible travel"),
    "R4_impossible_travel": ("account_takeover", "successful login implying >900 km/h travel since the last good login"),
    "R5_snooping": ("insider_snooping", ">=25 record opens outside caseload in 1 h, or >=30 distinct members off-hours"),
    "R6_bulk_export": ("insider_snooping", ">=5 MB of PHI exports in 24 h off-hours"),
    "R7_shared_bank": ("fraud_ring_billing", "bank account shared by >=3 providers on a bank change or claim"),
    "R8_ip_many_providers": ("fraud_ring_billing", ">=3 providers submitting from one IP in 24 h"),
}


def apply_rules(X: pd.DataFrame) -> pd.DataFrame:
    evt = X.evt_code.to_numpy()
    hits = {
        "R1_ip_fail_burst": (evt == LOGIN) & (X.ip_fails_5m >= 15) & (X.ip_users_5m >= 8),
        "R2_spray": (evt == LOGIN) & (X.ip_users_1h >= 40) & (X.ip_fails_1h <= 1.5 * X.ip_users_1h),
        "R3_new_ctx_sensitive": np.isin(evt, SENS) & (X.sess_new_ctx == 2),
        "R4_impossible_travel": (evt == LOGIN) & (X.is_fail == 0) & (X.geo_kmh > 900),
        "R5_snooping": (evt == PHI) & ((X.staff_outside_caseload_1h >= 25) | ((X.off_hours == 1) & (X.staff_members_1h >= 30))),
        "R6_bulk_export": (evt == EXPORT) & (X.staff_export_mb_24h >= 5) & (X.off_hours == 1),
        "R7_shared_bank": np.isin(evt, [CLAIM, BANK]) & (X.bank_shared_providers >= 3),
        "R8_ip_many_providers": np.isin(evt, [CLAIM, BANK]) & (X.ip_providers_24h >= 3),
    }
    return pd.DataFrame({k: np.asarray(v, dtype=bool) for k, v in hits.items()}, index=X.index)

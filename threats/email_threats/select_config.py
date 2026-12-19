"""Compare email model configurations without looking at the held-out template families.

For each of the 5 family-held-out draws used in train_email.py, only the *training* families are used here: they are
split 4 ways by family (GroupKFold), each candidate is trained on 3 groups and scored on the 4th, and the candidate's
score is its malicious recall at a 1% benign false-positive rate on those out-of-family predictions. The candidate with
the best mean score wins. The outer held-out families are scored too, but only reported (marked "not used to choose").

    python -m threats.email_threats.select_config        # ~15 min on 4 CPUs
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

import threats.email_threats.model as model_mod
from threats import config as C
from threats.email_threats.features import structured
from threats.email_threats.model import EmailModel
from threats.email_threats.train_email import CLASSES, thr_at_fpr

CANDIDATES = {
    "previous (C=0.5, no sender context)": dict(C_reg=0.5, use_context=False),
    "C=0.05, no sender context": dict(C_reg=0.05, use_context=False),
    "C=0.5 + sender context": dict(C_reg=0.5, use_context=True),
    "C=0.05 + sender context": dict(C_reg=0.05, use_context=True),
}


def held_out_draws(known, n=5, seed=3):
    """The same family draws as train_email.py (same seed, same order)."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        held = []
        for lab in CLASSES:
            fams = sorted(known.loc[known.label == lab, "family"].unique())
            held += list(rng.choice(fams, size=max(1, len(fams) // 3), replace=False))
        yield held


def main():
    df = pd.read_parquet(C.EMAILS_PATH)
    known = df[~df.novel].reset_index(drop=True)
    cache = structured(known).set_axis(known.email_id.to_numpy())          # header features once, not per fit
    model_mod.structured = lambda d: cache.loc[d.email_id.to_numpy()].set_axis(d.index)
    rows = []
    for rep, held in enumerate(held_out_draws(known)):
        tr = known[~known.family.isin(held)].reset_index(drop=True)
        te = known[known.family.isin(held)].reset_index(drop=True)
        ytr, yte = (tr.label != "benign").to_numpy(), (te.label != "benign").to_numpy()
        trf, va = train_test_split(tr, test_size=0.15, stratify=tr.label, random_state=rep)   # as train_email.py
        for name, kw in CANDIDATES.items():
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(4).split(tr, groups=tr.family):
                oof[b] = EmailModel(**kw).fit(tr.iloc[a], tr.label.iloc[a]).p_malicious(tr.iloc[b])
            inner = float((oof[ytr] >= thr_at_fpr(~ytr, oof)).mean())
            m = EmailModel(**kw).fit(trf, trf.label)
            thr = thr_at_fpr((va.label == "benign").to_numpy(), m.p_malicious(va))
            p = m.p_malicious(te)
            rows.append(dict(draw=rep, candidate=name, inner_recall_at_1pct_fpr=inner,
                             outer_benign_fpr=float((p[~yte] >= thr).mean()), outer_recall=float((p[yte] >= thr).mean())))
            print(json.dumps(rows[-1]), flush=True)
    res = pd.DataFrame(rows)
    summ = res.groupby("candidate", sort=False).agg(
        inner_recall_at_1pct_fpr=("inner_recall_at_1pct_fpr", "mean"),
        outer_benign_fpr=("outer_benign_fpr", "mean"), outer_benign_fpr_sd=("outer_benign_fpr", "std"),
        outer_recall=("outer_recall", "mean")).round(3)
    winner = summ.inner_recall_at_1pct_fpr.idxmax()
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUTPUT_DIR / "email_selection.json").write_text(json.dumps(dict(winner=winner, summary=summ.reset_index().to_dict("records"),
                                                                        runs=rows), indent=2))
    md = ["# Email model selection (leave-family-out CV inside the training families)", "",
          "Choice made on `inner_recall_at_1pct_fpr` only (out-of-family predictions on training families). "
          "The `outer_*` columns are the held-out families of train_email.py: reported, **not used to choose**.", "",
          summ.rename(columns={c: c + " (not used to choose)" for c in summ.columns if c.startswith("outer")}).to_markdown(), "",
          f"Best on inner CV: **{winner}**. Not shipped as the champion: it misses polished vendor-compromise email "
          "(see threats/README.md).", ""]
    (C.OUTPUT_DIR / "email_selection.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

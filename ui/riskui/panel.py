"""Member panel: features + scores + percentiles + tiers, shared by every page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import data, scoring, theme


@st.cache_data(show_spinner=False)
def _build(bundle_key: tuple, scores: pd.DataFrame, targets: tuple) -> pd.DataFrame:
    feat = data.load_features(bundle_key[0])
    df = feat.merge(scores, on="member_id", how="left", suffixes=("", "_score"))
    for name, col in targets:
        df[f"{name}_pctile"] = df[col].rank(pct=True)  # NaN scores stay NaN
        df[f"{name}_tier"] = df[f"{name}_pctile"].map(theme.tier_for_pctile)
    return df


def get_panel(bundle: scoring.ScoreBundle) -> pd.DataFrame:
    targets = tuple((t.name, t.score_col) for t in bundle.targets)
    return _build((bundle.version, bundle.source, bundle.model_desc, len(bundle.scores)), bundle.scores, targets)


def select_member(member_id: str):
    st.session_state["member_id"] = member_id
    st.query_params["member"] = member_id


def current_member(default: str | None = None) -> str | None:
    return st.query_params.get("member") or st.session_state.get("member_id") or default


def fmt_target(t: scoring.Target, v) -> str:
    if v != v or v is None:
        return "n/a"
    return f"{v:.0%}" if t.kind == "prob" else f"${v:,.0f}"


def source_banner(bundle: scoring.ScoreBundle):
    if bundle.source == "placeholder":
        st.info("**Placeholder scores.** " + bundle.model_desc, icon=":material/science:")
    else:
        st.caption(f"Scores: {bundle.model_desc}")

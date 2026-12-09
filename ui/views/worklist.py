"""Ranked member worklist for care managers."""
import pandas as pd
import streamlit as st

from riskui import data, panel, scoring, theme

bundle = scoring.get_bundle()
df = panel.get_panel(bundle)

st.title("Outreach worklist")
st.caption("Members ranked by predicted risk. Select a row to open the member's detail page.")
panel.source_banner(bundle)

# ---------------------------------------------------------------- filters (one row + more)
tnames = [t.name for t in bundle.targets]
default_rank = "readmit_30d" if "readmit_30d" in tnames else tnames[0]
c1, c2, c3, c4, c5 = st.columns([2.2, 2.2, 1.6, 1.4, 1.8])
rank_by = c1.selectbox("Rank by", tnames, index=tnames.index(default_rank),
                       format_func=lambda n: bundle.target(n).label)
T = bundle.target(rank_by)
# Readmission scores exist only for recent discharges, so show all of them by default.
tiers = c2.multiselect("Risk tier", theme.TIER_ORDER, key=f"tiers_{rank_by}",
                       default=theme.TIER_ORDER if rank_by == "readmit_30d" else ["Very high", "High"],
                       help="Percentile of the ranking score: Very high = top 1%, High = top 5%, Rising = top 20%.")
plans = c3.multiselect("Plan", sorted(df["plan_type"].dropna().unique()), placeholder="All plans")
genders = c4.multiselect("Sex", sorted(df["gender"].dropna().unique()), placeholder="All")
search = c5.text_input("Member ID", placeholder="e.g. M0000123")

with st.expander("More filters"):
    m1, m2, m3, m4 = st.columns(4)
    age = m1.slider("Age", int(df["age"].min()), int(df["age"].max()),
                    (int(df["age"].min()), int(df["age"].max())))
    recent = m2.checkbox("Discharged in last 30 days")
    ed_freq = m2.checkbox("2+ ED visits in 6 months")
    min_lace = m3.slider("Minimum LACE", 0, int(df["lace_total"].max()), 0)
    conds = m4.multiselect("Has condition (any)", data.condition_columns(df), format_func=data.pretty_condition)

f = df[df[T.score_col].notna()].copy()
if tiers:
    f = f[f[f"{rank_by}_tier"].isin(tiers)]
if plans:
    f = f[f["plan_type"].isin(plans)]
if genders:
    f = f[f["gender"].isin(genders)]
if search:
    f = f[f["member_id"].str.contains(search.strip(), case=False)]
f = f[f["age"].between(*age)]
if recent:
    f = f[f["days_since_last_ip_discharge"] <= 30]
if ed_freq:
    f = f[f["ed_visits_6mo"] >= 2]
if min_lace:
    f = f[f["lace_total"] >= min_lace]
if conds:
    f = f[f[conds].max(axis=1) == 1]
f = f.sort_values(T.score_col, ascending=False)

# ---------------------------------------------------------------- summary tiles
k1, k2, k3, k4 = st.columns(4)
k1.metric("Members in list", f"{len(f):,}", help=f"of {df[T.score_col].notna().sum():,} scored")
for col, t in zip((k2, k3), bundle.prob_targets[:2]):
    col.metric(f"Expected {t.short}", f"{f[t.score_col].sum():,.0f}",
               help=f"Expected number of members with a {t.label.lower()}: sum of predicted probabilities across the list")
cost_t = next((t for t in bundle.targets if t.kind == "cost"), None)
if cost_t:
    k4.metric(f"Predicted {cost_t.short}", f"${f[cost_t.score_col].sum() / 1e6:,.2f}M")

# ---------------------------------------------------------------- table
drv = scoring.top_driver(bundle.drivers, rank_by)
f["top_driver"] = f["member_id"].map(drv)
f["rank"] = range(1, len(f) + 1)
f["conditions"] = f[data.condition_columns(df)].sum(axis=1)

cols = {"rank": st.column_config.NumberColumn("#", width=45),
        "member_id": st.column_config.TextColumn("Member"),
        "age": st.column_config.NumberColumn("Age", width=50),
        "gender": st.column_config.TextColumn("Sex", width=45),
        "plan_type": st.column_config.TextColumn("Plan"),
        f"{rank_by}_tier": st.column_config.TextColumn("Tier")}
for t in bundle.targets:
    if t.kind == "prob":
        cols[t.score_col] = st.column_config.ProgressColumn(
            t.short, help=t.label, format="percent", min_value=0.0, max_value=float(max(df[t.score_col].max(), 0.01)))
    else:
        cols[t.score_col] = st.column_config.NumberColumn(t.short, help=f"Predicted {t.label.lower()}", format="$%.0f")
cols.update({
    "top_driver": st.column_config.TextColumn("Top risk drivers", width="medium"),
    "lace_total": st.column_config.NumberColumn("LACE", width="small"),
    "hcc_risk_score": st.column_config.NumberColumn("RAF", format="%.2f", width="small"),
    "days_since_last_ip_discharge": st.column_config.NumberColumn("Since d/c", help="Days since last inpatient discharge", format="%d"),
    "ed_visits_6mo": st.column_config.NumberColumn("ED 6 mo", width="small"),
    "conditions": st.column_config.NumberColumn("Cond.", help="Charlson conditions coded in 12 months", width="small"),
})
# Put the ranking score right after the tier.
order = list(cols)
order.remove(T.score_col)
order.insert(order.index(f"{rank_by}_tier") + 1, T.score_col)

event = st.dataframe(f[order], column_config=cols, hide_index=True, use_container_width=True, height=560,
                     on_select="rerun", selection_mode="single-row", key=f"wl_{rank_by}")
st.download_button("Download list (CSV)", f[order].to_csv(index=False), "worklist.csv", "text/csv",
                   icon=":material/download:")

sel = event.selection.rows if event and event.selection else []
if sel:
    mid = f.iloc[sel[0]]["member_id"]
    panel.select_member(mid)
    st.switch_page("views/member.py", query_params={"member": mid})

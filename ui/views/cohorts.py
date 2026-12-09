"""Cohort summary: who the high-risk members are and where predicted cost concentrates."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskui import data, panel, scoring, theme

bundle = scoring.get_bundle()
df = panel.get_panel(bundle)

st.title("Cohort summary")
panel.source_banner(bundle)

tnames = [t.name for t in bundle.prob_targets]
c1, c2 = st.columns([2, 3])
tn = c1.selectbox("Risk score", tnames, index=tnames.index("ip_admit_90d") if "ip_admit_90d" in tnames else 0,
                  format_func=lambda n: bundle.target(n).label)
T = bundle.target(tn)
plans = c2.multiselect("Plan", sorted(df["plan_type"].dropna().unique()), placeholder="All plans")
d = df[df[T.score_col].notna()]
if plans:
    d = d[d["plan_type"].isin(plans)]
cost_t = next((t for t in bundle.targets if t.kind == "cost"), None)

k = st.columns(4)
k[0].metric("Members scored", f"{len(d):,}")
k[1].metric(f"Mean {T.label.lower()} risk", f"{d[T.score_col].mean():.1%}")
k[2].metric("High or very high tier", f"{d[f'{tn}_tier'].isin(['High', 'Very high']).sum():,}")
if cost_t:
    k[3].metric(f"Predicted {cost_t.label.lower()}", f"${d[cost_t.score_col].sum() / 1e6:,.2f}M")

# ---------------------------------------------------------------- tier mix by plan
a, b = st.columns(2, gap="large")
with a:
    mix = (d.groupby(["plan_type", f"{tn}_tier"]).size().unstack(fill_value=0)
           .reindex(columns=theme.TIER_ORDER, fill_value=0))
    share = mix.div(mix.sum(axis=1), axis=0)
    fig = go.Figure()
    for tier in ["Very high", "High", "Rising"]:  # stacked from the axis outward
        fig.add_bar(y=share.index, x=share[tier], name=tier, orientation="h",
                    marker=dict(color=theme.TIER_COLORS[tier], line=dict(color=theme.SURFACE, width=2)),
                    customdata=mix[tier], hovertemplate=f"{tier}: %{{x:.1%}} (%{{customdata}} members)<extra>%{{y}}</extra>")
    fig.update_layout(barmode="stack", height=320, xaxis_tickformat=".0%", title="Share of members in elevated tiers, by plan",
                      legend_traceorder="normal")
    st.plotly_chart(fig, use_container_width=True)
with b:
    if cost_t:
        s = np.sort(d[cost_t.score_col].to_numpy())[::-1]
        cum = np.cumsum(s) / s.sum()
        x = np.arange(1, len(s) + 1) / len(s)
        fig = go.Figure(go.Scatter(x=x, y=cum, mode="lines", line=dict(color=theme.SERIES[0], width=2),
                                   hovertemplate="Top %{x:.0%} of members → %{y:.0%} of predicted cost<extra></extra>"))
        for q in (0.05, 0.20):
            v = cum[int(q * len(s)) - 1]
            fig.add_annotation(x=q, y=v, text=f"top {q:.0%} → {v:.0%}", showarrow=True, arrowhead=0,
                               ax=40, ay=20, font=dict(color=theme.INK))
        fig.update_layout(height=300, xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          xaxis_title="Members, highest predicted cost first", yaxis_title="Share of predicted cost",
                          title="Predicted cost concentration")
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- condition prevalence
a, b = st.columns(2, gap="large")
with a:
    hi = d[f"{tn}_tier"].isin(["High", "Very high"])
    cc = data.condition_columns(d)
    prev = pd.DataFrame({"High-risk (top 5%)": d.loc[hi, cc].mean(), "Everyone else": d.loc[~hi, cc].mean()})
    prev = prev.sort_values("High-risk (top 5%)").tail(10)
    prev.index = [data.pretty_condition(c) for c in prev.index]
    fig = go.Figure()
    for i, col in enumerate(["Everyone else", "High-risk (top 5%)"]):
        fig.add_bar(y=prev.index, x=prev[col], name=col, orientation="h",
                    marker=dict(color=[theme.SEQ["250"], theme.SEQ["550"]][i], cornerradius=4),
                    hovertemplate=f"{col}: %{{x:.1%}}<extra>%{{y}}</extra>")
    fig.update_layout(barmode="group", height=380, xaxis_tickformat=".0%", bargap=0.3, bargroupgap=0.1,
                      title="Condition prevalence: high-risk vs everyone else", legend_traceorder="reversed")
    st.plotly_chart(fig, use_container_width=True)
with b:
    g = st.segmented_control("Group by", ["ethnicity", "gender", "age band"], default="age band") or "age band"
    dd = d.assign(**{"age band": pd.cut(d["age"], [0, 44, 64, 74, 84, 200],
                                        labels=["<45", "45–64", "65–74", "75–84", "85+"])})
    grp = dd.groupby(g, observed=True).agg(members=("member_id", "size"), risk=(T.score_col, "mean"))
    fig = go.Figure(go.Bar(x=grp.index.astype(str), y=grp["risk"], customdata=grp["members"],
                           marker=dict(color=theme.SERIES[0], cornerradius=4),
                           hovertemplate="%{x}: %{y:.1%} mean risk (%{customdata} members)<extra></extra>"))
    fig.update_layout(height=380, yaxis_tickformat=".0%", title=f"Mean {T.label.lower()} risk by {g}")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- risk vs cost scatter
if cost_t:
    st.subheader("Risk versus predicted cost")
    sc = d.sample(min(len(d), 3000), random_state=1)
    fig = go.Figure()
    for i, (lab, mask) in enumerate([("Discharged in last 30 days", sc["days_since_last_ip_discharge"] <= 30),
                                     ("Other members", ~(sc["days_since_last_ip_discharge"] <= 30))][::-1]):
        s = sc[mask]
        fig.add_scatter(x=s[T.score_col], y=s[cost_t.score_col], mode="markers", name=lab, text=s["member_id"],
                        marker=dict(size=8, color=[theme.SEQ["250"], theme.SERIES[1]][i], opacity=0.75,
                                    line=dict(color=theme.SURFACE, width=1)),
                        hovertemplate="%{text}<br>Risk %{x:.1%}<br>Cost $%{y:,.0f}<extra></extra>")
    fig.update_layout(height=420, xaxis_tickformat=".0%", yaxis_type="log", yaxis_tickvals=[300, 1000, 3000, 10000, 30000, 100000, 300000],
                      yaxis_ticktext=["$300", "$1k", "$3k", "$10k", "$30k", "$100k", "$300k"],
                      xaxis_title=T.label + " risk", yaxis_title=f"Predicted {cost_t.label.lower()} (log scale)")
    st.plotly_chart(fig, use_container_width=True)

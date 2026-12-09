"""Member detail: risk scores, drivers, conditions, labs, vitals and utilization history."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskui import data, panel, scoring, theme



def _fmt_val(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x != x:
        return "missing"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.2f}".rstrip("0").rstrip(".")


bundle = scoring.get_bundle()
df = panel.get_panel(bundle)
ids = df.sort_values(bundle.targets[0].score_col, ascending=False, na_position="last")["member_id"].tolist()

mid = panel.current_member(ids[0])
if mid not in ids:
    st.warning(f"Member {mid} not found; showing the top-ranked member.")
    mid = ids[0]
top = st.columns([3, 1])
choice = top[0].selectbox("Member", ids, index=ids.index(mid), help="Type to search; list is ordered by risk")
if choice != mid:
    panel.select_member(choice)
    st.rerun()
if top[1].button("Back to worklist", icon=":material/arrow_back:"):
    st.switch_page("views/worklist.py")

m = df[df["member_id"] == mid].iloc[0]
st.title(f"Member {mid}")
st.caption(f"{int(m['age'])} y · {m['gender']} · {m['ethnicity']} · {m['plan_type']} · "
           f"HCC RAF {m['hcc_risk_score']:.2f} · as of {data.INDEX_DATE:%Y-%m-%d}")
panel.source_banner(bundle)

# ---------------------------------------------------------------- risk tiles
cols = st.columns(len(bundle.targets))
for c, t in zip(cols, bundle.targets):
    v, pct, tier = m[t.score_col], m.get(f"{t.name}_pctile"), m.get(f"{t.name}_tier")
    sub = f"{tier} · top {max(1, round((1 - pct) * 100))}%" if pct == pct and pct is not None else \
        "Not applicable (no discharge in the 30 days before index)" if t.name == "readmit_30d" else "n/a"
    base = df[t.score_col].mean()
    c.metric(t.label, panel.fmt_target(t, v), help=f"Population mean: {panel.fmt_target(t, base)}")
    c.caption(sub)

# ---------------------------------------------------------------- drivers + conditions
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Top risk drivers")
    avail = [t for t in bundle.targets if ((bundle.drivers["member_id"] == mid) & (bundle.drivers["target"] == t.name)).any()]
    if not avail:
        st.caption("No driver data for this member.")
    else:
        dt = st.segmented_control("Target", [t.name for t in avail], default=avail[0].name,
                                  format_func=lambda n: bundle.target(n).short, label_visibility="collapsed") or avail[0].name
        d = bundle.drivers[(bundle.drivers["member_id"] == mid) & (bundle.drivers["target"] == dt)].copy()
        d = d.reindex(d["shap_value"].abs().sort_values(ascending=False).index).head(8).iloc[::-1]
        d["label"] = d["feature"].map(scoring.feature_label)
        d["val"] = d["feature_value"].map(_fmt_val)
        fig = go.Figure(go.Bar(
            x=d["shap_value"], y=d["label"] + "  (" + d["val"] + ")", orientation="h",
            marker=dict(color=np.where(d["shap_value"] > 0, theme.DIVERGING["pos"], theme.DIVERGING["neg"]),
                        cornerradius=4),
            hovertemplate="%{y}<br>Contribution %{x:+.3f}<extra></extra>"))
        d = d[d["shap_value"].abs() > 1e-9]
        fig.update_layout(height=320, xaxis_title="Contribution to risk (model link scale)",
                          title=dict(text="Red raises this member's risk above average, blue lowers it",
                                     font=dict(size=13, color=theme.INK2), x=0, xanchor="left"))
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Conditions")
    conds = [data.pretty_condition(c) for c in data.condition_columns(df) if m[c] == 1]
    st.markdown(" ".join(f":blue-badge[{c}]" for c in conds) if conds else "_None coded in last 12 months_")
    st.markdown(f"Charlson {int(m['charlson_raw_score'])} · HCC count {int(m['claims_hcc_count'])} · "
                f"new HCCs in last 6 mo {int(m['claims_hcc_new_6mo'])}")
    st.subheader("Readmission indices")
    s1, s2 = st.columns(2)
    s1.metric("LACE", int(m["lace_total"]), help="L + A + C + E; ≥10 is commonly treated as high risk")
    s2.metric("HOSPITAL", int(m["hospital_total"]), help="≥5 is commonly treated as high risk")
    last = m["days_since_last_ip_discharge"]
    dest = "home" if m["last_discharge_to_home"] == 1 else "SNF" if m["last_discharge_to_snf"] == 1 else "other"
    st.markdown(f"Last discharge: **{int(last)} days ago**, to {dest}" if last == last else "No inpatient stay on record")

# ---------------------------------------------------------------- utilization history
st.subheader("Utilization history (24 months before index)")
claims = data.load_claims()
mc = claims[claims["member_id"] == mid].copy()
u1, u2, u3, u4 = st.columns(4)
u1.metric("IP admits (12 mo)", int(m["ip_admits_12mo"]))
u2.metric("ED visits (12 mo)", int(m["ed_visits_12mo"]))
u3.metric("OP visit days (12 mo)", int(m["op_visits_12mo"]))
u4.metric("Paid (12 mo)", f"${m['total_paid_12mo']:,.0f}")
if mc.empty:
    st.caption("No claims before the index date.")
else:
    mc["month"] = mc["service_from"].dt.to_period("M").dt.to_timestamp()
    monthly = mc.groupby(["month", "claim_type"])["paid_amt"].sum().unstack(fill_value=0)
    months = pd.date_range(data.INDEX_DATE - pd.DateOffset(months=24), data.INDEX_DATE - pd.DateOffset(months=1), freq="MS")
    monthly = monthly.reindex(months, fill_value=0)
    fig = go.Figure()
    for ct in ["IP", "ED", "OP"]:
        if ct in monthly:
            fig.add_bar(x=monthly.index, y=monthly[ct], name=ct, marker=dict(color=theme.CLAIM_COLORS[ct],
                        line=dict(color=theme.SURFACE, width=1)),
                        hovertemplate=f"{ct} %{{x|%b %Y}}: $%{{y:,.0f}}<extra></extra>")
    fig.update_layout(barmode="stack", height=280, yaxis_title="Paid ($)", yaxis_tickprefix="$",
                      title="Paid amount by month and setting")
    st.plotly_chart(fig, use_container_width=True)

    enc = mc[mc["claim_type"].isin(["IP", "ED"])].sort_values("service_from", ascending=False)
    if len(enc):
        enc["los_days"] = (enc["service_to"] - enc["service_from"]).dt.days
        enc["discharge"] = enc["discharge_status"].map({"01": "Home", "06": "Home health", "03": "SNF", "02": "Transfer"}).fillna("–")
        st.markdown("**Inpatient and ED encounters**")
        st.dataframe(enc[["service_from", "service_to", "claim_type", "los_days", "primary_dx", "discharge",
                          "facility_id", "rendering_provider_id", "paid_amt"]],
                     hide_index=True, use_container_width=True, height=min(38 * (len(enc) + 1), 300),
                     column_config={"service_from": st.column_config.DateColumn("From"),
                                    "service_to": st.column_config.DateColumn("To"),
                                    "claim_type": "Type", "los_days": "LOS (days)", "primary_dx": "Primary dx",
                                    "discharge": "Discharged to", "facility_id": "Facility",
                                    "rendering_provider_id": "Provider",
                                    "paid_amt": st.column_config.NumberColumn("Paid", format="dollar")})

# ---------------------------------------------------------------- labs and vitals
st.subheader("Labs and vitals")
labs = data.load_labs()
ml = labs[labs["member_id"] == mid].sort_values("result_date")
lc, vc = st.columns([3, 2], gap="large")
with lc:
    if ml.empty:
        st.caption("No lab results on record.")
    else:
        latest = ml.groupby("lab_name").tail(1).set_index("lab_name")
        rows = []
        for name, (unit, rule, lo, hi) in data.LABS.items():
            if name in latest.index:
                v = latest.loc[name, "value"]
                abn = (lo is not None and v < lo) or (hi is not None and (v > hi if name != "a1c" else v >= hi))
                rows.append({"Lab": name.upper() if len(name) <= 4 else name.capitalize(), "Latest": v, "Unit": unit,
                             "Date": latest.loc[name, "result_date"].date(), "Abnormal if": rule,
                             "Flag": "⚠ Abnormal" if abn else "Normal"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        names = [n for n in data.LABS if n in ml["lab_name"].unique()]
        pick = st.selectbox("Trend", names, format_func=lambda n: n.upper() if len(n) <= 4 else n.capitalize())
        tr = ml[ml["lab_name"] == pick]
        unit, rule, lo, hi = data.LABS[pick]
        fig = go.Figure(go.Scatter(x=tr["result_date"], y=tr["value"], mode="lines+markers",
                                   line=dict(color=theme.SERIES[0], width=2), marker=dict(size=8),
                                   hovertemplate="%{x|%Y-%m-%d}: %{y}" + f" {unit}<extra></extra>"))
        for thr in (lo, hi):
            if thr is not None:
                fig.add_hline(y=thr, line=dict(color=theme.CRITICAL, dash="dot", width=1),
                              annotation_text=f"threshold {thr}", annotation_font_color=theme.INK2)
        fig.update_layout(height=240, yaxis_title=unit, title=f"{pick.capitalize()} over time")
        st.plotly_chart(fig, use_container_width=True)
with vc:
    vit = data.load_vitals()
    mv = vit[vit["member_id"] == mid].sort_values("obs_date").groupby("vital_name").tail(1)
    if mv.empty:
        st.caption("No vitals on record.")
    else:
        mv = mv.assign(vital=mv["vital_name"].str.replace("_", " ").str.capitalize())
        st.dataframe(mv[["vital", "value", "obs_date"]], hide_index=True, use_container_width=True,
                     column_config={"vital": "Vital", "value": "Latest", "obs_date": st.column_config.DateColumn("Date")})

with st.expander("All features for this member"):
    feats = m.drop(labels=[c for c in m.index if c.endswith(("_pctile", "_tier"))]).to_frame("value")
    st.dataframe(feats.astype(str), use_container_width=True, height=400)

"""Model performance on held-out rows: champion vs baselines, calibration, top-k precision, subgroups."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from riskui import data
from riskui import metrics as M
from riskui import panel, scoring, theme

MODEL_NAMES = {"lace": "LACE index", "hospital": "HOSPITAL score", "logistic_regression": "Logistic regression",
               "lightgbm": "LightGBM", "xgboost": "XGBoost", "xgboost_calibrated": "XGBoost (calibrated)",
               "lightgbm_calibrated": "LightGBM (calibrated)", "prior_cost": "Prior-year cost",
               "hcc_score": "HCC score", "tweedie_glm": "Tweedie GLM", "placeholder": "Placeholder model",
               "ft_transformer": "FT-Transformer"}
BASELINES = {"lace", "hospital", "logistic_regression", "prior_cost", "hcc_score", "tweedie_glm"}


ROLE_NAMES = {"champion": "Champion", "champion_calibrated": "Champion (calibrated)", "runner_up": "Runner-up",
              "baseline": "Baseline", "challenger": "Challenger"}


def mname(m):
    return MODEL_NAMES.get(m, m.replace("_", " "))


def role(m):
    r = (reported.get(m) or {}).get("role")
    if r:
        return ROLE_NAMES.get(r, r.replace("_", " ").capitalize())
    return "Champion" if m == champ else "Baseline" if m in BASELINES else "Challenger"


bundle = scoring.get_bundle()
st.title("Model performance")
panel.source_banner(bundle)

ev = bundle.evals
if ev.empty:
    st.warning("No held-out predictions are available for the current scores.")
    st.stop()
targets = [t for t in bundle.targets if t.name in set(ev["target"])]
tn = st.segmented_control("Target", [t.name for t in targets], default=targets[0].name,
                          format_func=lambda n: bundle.target(n).label) or targets[0].name
T = bundle.target(tn)
e = ev[(ev["target"] == tn) & ev["y_true"].notna() & ev["y_pred"].notna()]
champ = bundle.champions.get(tn) or e["model"].iloc[0]
models = list(dict.fromkeys(e["model"]))
reported = ((bundle.metrics.get(tn) or {}).get("models") or {})

ce = e[e["model"] == champ]
y, p = ce["y_true"].to_numpy(float), ce["y_pred"].to_numpy(float)
if bundle.source == "placeholder":
    st.caption("Out-of-fold predictions for all members: each score comes from a model that did not see that member's outcome.")
else:
    st.caption(f"Held-out test rows from the model pipeline ({len(ce):,} rows). Champion: **{mname(champ)}**.")


def ci(model, key):
    c = ((reported.get(model.removesuffix("_calibrated")) or reported.get(model) or {}).get("test") or {}).get(f"{key}_ci95")
    return f"{c[0]:.2f}–{c[1]:.2f}" if c else None


if T.kind == "prob":
    base = y.mean()
    k = st.columns(5)
    k[0].metric("AUROC", f"{M.auroc(y, p):.3f}", help=f"95% CI {ci(champ, 'auroc')}" if ci(champ, "auroc") else None)
    k[1].metric("AUPRC", f"{M.average_precision(y, p):.3f}", help=f"Base rate {base:.1%}")
    k[2].metric("Precision @ top 5%", f"{M.precision_at(y, p, .05):.1%}",
                help="Share of the top 5% by score who had the outcome")
    k[3].metric("Lift @ top 5%", f"{M.precision_at(y, p, .05) / base:.1f}×")
    k[4].metric("Brier score", f"{M.brier(y, p):.4f}")
    st.caption(f"{int(y.sum()):,} events among {len(y):,} rows (base rate {base:.1%}).")

    # Compare champion with the better clinical index (LACE or HOSPITAL).
    idx = [m for m in ("lace", "hospital") if m in models]
    ref = max(idx, key=lambda m: M.auroc(e.loc[e["model"] == m, "y_true"], e.loc[e["model"] == m, "y_pred"])) if idx else None
    pair = [(champ, theme.SERIES[0])] + ([(ref, theme.SERIES[1])] if ref else [])

    a, b, c = st.columns(3, gap="medium")
    with a:
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=theme.GRID, dash="dot"),
                        hoverinfo="skip", showlegend=False)
        for m, col in pair:
            s = e[e["model"] == m]
            fx, ty = M.roc_curve(s["y_true"], s["y_pred"])
            fig.add_scatter(x=fx, y=ty, mode="lines", name=mname(m), line=dict(color=col, width=2),
                            hovertemplate=mname(m) + "<br>FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>")
        fig.update_layout(height=340, title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = go.Figure()
        for m, col in pair:
            s = e[e["model"] == m]
            rc, pr = M.pr_curve(s["y_true"], s["y_pred"])
            fig.add_scatter(x=rc, y=pr, mode="lines", name=mname(m), line=dict(color=col, width=2),
                            hovertemplate=mname(m) + "<br>Recall %{x:.2f}, precision %{y:.2f}<extra></extra>")
        fig.add_hline(y=base, line=dict(color=theme.INK2, dash="dot", width=1),
                      annotation_text=f"base rate {base:.1%}", annotation_font_color=theme.INK2)
        fig.update_layout(height=340, title="Precision–recall", xaxis_title="Recall", yaxis_title="Precision",
                          yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    with c:
        cal = M.calibration_deciles(y, p)
        mx = float(max(cal["predicted"].max(), cal["observed"].max()) * 1.05)
        fig = go.Figure()
        fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=theme.GRID, dash="dot"),
                        hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=cal["predicted"], y=cal["observed"], mode="lines+markers", name=mname(champ),
                        line=dict(color=theme.SERIES[0], width=2), marker=dict(size=8), customdata=cal["bin"],
                        hovertemplate="Decile %{customdata}<br>Predicted %{x:.1%}<br>Observed %{y:.1%}<extra></extra>")
        fig.update_layout(height=340, title="Calibration by decile (champion)", xaxis_tickformat=".0%",
                          yaxis_tickformat=".0%", xaxis_title="Mean predicted", yaxis_title="Observed rate")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Champion against baselines")
    rows = []
    for m in models:
        s = e[e["model"] == m]
        ys, ps = s["y_true"].to_numpy(float), s["y_pred"].to_numpy(float)
        ps_j = ps + np.random.default_rng(0).random(len(ps)) * 1e-9  # break ties for top-k on integer scores
        rows.append({"Model": mname(m), "Role": role(m),
                     "AUROC": M.auroc(ys, ps), "AUROC 95% CI": ci(m, "auroc") or "",
                     "AUPRC": M.average_precision(ys, ps), "Precision @ top 5%": 100 * M.precision_at(ys, ps_j, .05)})
    st.dataframe(pd.DataFrame(rows).sort_values("AUROC", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"AUROC": st.column_config.NumberColumn(format="%.3f"),
                                "AUPRC": st.column_config.NumberColumn(format="%.3f"),
                                "Precision @ top 5%": st.column_config.NumberColumn(format="%.1f%%")})
    if bundle.source == "placeholder":
        st.caption("LACE and HOSPITAL are evaluated as ranking scores (integer points), so only AUROC, AUPRC and top-k apply.")

    st.subheader("Subgroup check (champion)")
    st.caption("Discrimination and calibration by group. Large gaps between groups warrant review before use in outreach.")
    g = st.segmented_control("Group", ["gender", "ethnicity", "plan_type"], default="gender",
                             format_func=lambda x: x.replace("_", " ").capitalize()) or "gender"
    demo = data.load_features()[["member_id", "gender", "ethnicity", "plan_type"]]
    cg = ce.merge(demo, on="member_id", how="left")
    cut = np.quantile(cg["y_pred"], .95)
    rows = []
    for key, s in cg.groupby(g):
        ys, ps = s["y_true"].to_numpy(float), s["y_pred"].to_numpy(float)
        rows.append({"Group": key, "Rows": len(s), "Events": int(ys.sum()), "AUROC": M.auroc(ys, ps),
                     "Mean predicted": 100 * ps.mean(), "Observed rate": 100 * ys.mean(),
                     "Share in top 5%": 100 * (ps >= cut).mean()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"AUROC": st.column_config.NumberColumn(format="%.3f"),
                                "Mean predicted": st.column_config.NumberColumn(format="%.1f%%"),
                                "Observed rate": st.column_config.NumberColumn(format="%.1f%%"),
                                "Share in top 5%": st.column_config.NumberColumn(format="%.1f%%")})
else:
    k = st.columns(4)
    k[0].metric("Normalized Gini", f"{M.gini(y, p):.3f}")
    k[1].metric("Top 5% capture", f"{M.capture_at(y, p, .05):.0%}", help="Share of actual dollars held by the top 5% by prediction")
    k[2].metric("MAE", f"${np.mean(np.abs(y - p)):,.0f}")
    k[3].metric("Predicted / actual total", f"{p.sum() / y.sum():.2f}×")
    cal = M.calibration_deciles(y, p)
    fig = go.Figure()
    fig.add_bar(x=cal["bin"], y=cal["predicted"], name="Predicted", marker=dict(color=theme.SEQ["250"], cornerradius=4),
                hovertemplate="Decile %{x}: predicted $%{y:,.0f}<extra></extra>")
    fig.add_bar(x=cal["bin"], y=cal["observed"], name="Actual", marker=dict(color=theme.SEQ["550"], cornerradius=4),
                hovertemplate="Decile %{x}: actual $%{y:,.0f}<extra></extra>")
    fig.update_layout(barmode="group", height=360, yaxis_tickprefix="$", xaxis_title="Prediction decile (10 = highest)",
                      yaxis_title="Mean cost per row", title=f"Mean predicted vs actual cost by decile ({mname(champ)})",
                      xaxis_dtick=1)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Champion against baselines")
    rows = []
    for m in models:
        s = e[e["model"] == m]
        ys, ps = s["y_true"].to_numpy(float), s["y_pred"].to_numpy(float)
        rows.append({"Model": mname(m), "Role": role(m),
                     "Gini": M.gini(ys, ps), "Top 5% capture": 100 * M.capture_at(ys, ps, .05),
                     "MAE": np.mean(np.abs(ys - ps)), "Predicted / actual": ps.sum() / ys.sum()})
    st.dataframe(pd.DataFrame(rows).sort_values("Gini", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"Gini": st.column_config.NumberColumn(format="%.3f"),
                                "Top 5% capture": st.column_config.NumberColumn(format="%.1f%%"),
                                "MAE": st.column_config.NumberColumn(format="$%.0f"),
                                "Predicted / actual": st.column_config.NumberColumn(format="%.2f")})

if bundle.metrics:
    with st.expander("Raw metrics.json from the model pipeline"):
        st.json(bundle.metrics.get(tn, {}), expanded=False)

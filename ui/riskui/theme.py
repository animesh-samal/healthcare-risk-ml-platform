"""Chart palette and Plotly defaults (light theme; validated reference palette from the dataviz method)."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

SERIES = ["#257de0", "#f47230", "#00b894"]  # first three slots validate all-pairs (scatter-safe)
CLAIM_COLORS = {"IP": SERIES[0], "ED": SERIES[1], "OP": SERIES[2]}
SEQ = {"250": "#84b9f3", "400": "#338ced", "550": "#1b64be", "700": "#0e3d7e"}
TIER_ORDER = ["Very high", "High", "Rising", "Low"]
TIER_COLORS = {"Very high": SEQ["700"], "High": SEQ["550"], "Rising": SEQ["400"], "Low": SEQ["250"]}
DIVERGING = {"pos": "#dc3c3d", "neg": "#257de0"}  # raises risk / lowers risk
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
CRITICAL = "#dc3c3d"

pio.templates["riskui"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    margin=dict(l=10, r=10, t=78, b=10), hoverlabel=dict(bgcolor=SURFACE, font_color=INK, bordercolor=GRID),
    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, xanchor="left", font=dict(color=INK2)),
    bargap=0.25, title=dict(font=dict(size=15, color=INK), x=0.005, xanchor="left", xref="container", y=1, yref="container", yanchor="top", pad=dict(t=10)),
))
pio.templates.default = "riskui"


def tier_for_pctile(pct):
    """pct = percentile rank in [0, 1] where 1 is highest risk."""
    if pct != pct:  # NaN
        return None
    if pct >= 0.99:
        return "Very high"
    if pct >= 0.95:
        return "High"
    if pct >= 0.80:
        return "Rising"
    return "Low"

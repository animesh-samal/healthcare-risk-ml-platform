"""Care-manager risk dashboard. Run from healthcare_mock_data/:  streamlit run ui/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Care Risk Worklist", page_icon=":material/monitor_heart:", layout="wide")

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "worklist.py", title="Worklist", icon=":material/format_list_numbered:", default=True),
    st.Page(VIEWS / "member.py", title="Member detail", icon=":material/person:", url_path="member"),
    st.Page(VIEWS / "cohorts.py", title="Cohort summary", icon=":material/groups:", url_path="cohorts"),
    st.Page(VIEWS / "performance.py", title="Model performance", icon=":material/insights:", url_path="performance"),
]
from riskui import data  # noqa: E402

VERSION_NOTES = {"v1": "original mock data", "v2": "realistic readmission"}
with st.sidebar:
    st.markdown("**Care Risk Worklist**")
    st.caption("Synthetic members · as of 2026-07-01")
    versions = data.available_versions()
    if len(versions) > 1:
        if st.session_state.get("data_version") not in versions:
            st.session_state["data_version"] = data.current_version()
        st.selectbox("Data and model version", versions, key="data_version",
                     format_func=lambda v: f"{v} · {VERSION_NOTES.get(v, 'models/output_' + v)}",
                     help="Each version has its own synthetic members, claims and trained models. "
                          "Member IDs are not the same people across versions.")
nav = st.navigation(pages)
nav.run()

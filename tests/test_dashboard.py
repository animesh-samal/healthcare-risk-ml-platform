"""Smoke test for the live Streamlit dashboard: every page renders with the data committed in the repo, with no
exception. Streamlit Cloud redeploys on every push to main, so a broken page would go straight to the public demo."""
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

from conftest import ROOT  # noqa: E402

APP = str(ROOT / "ui" / "app.py")
PAGES = ["views/worklist.py", "views/member.py", "views/cohorts.py", "views/performance.py"]


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_error(page, version):
    """Both data versions offered in the sidebar (v1 default, v2 realistic readmission)."""
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.session_state["data_version"] = version
    at.run()
    if page != PAGES[0]:
        at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.main.children) > 0


def test_worklist_shows_ranked_members():
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.dataframe, "the worklist table did not render"
    assert len(at.dataframe[0].value) > 0

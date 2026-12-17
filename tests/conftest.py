"""Shared fixtures. Tests run from the repo root: `pytest` (see pyproject.toml)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def raw_tables():
    """v1 raw tables, cut to a 600-member sample so the leakage tests run in seconds."""
    from models import cohort
    t = cohort.load_tables()
    keep = set(t["members"].member_id.sample(600, random_state=0))
    return {k: v[v.member_id.isin(keep)].reset_index(drop=True) for k, v in t.items()}

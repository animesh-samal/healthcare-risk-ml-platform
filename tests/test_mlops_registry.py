"""End-to-end MLflow registry flow in a throwaway local store: train a champion, train a challenger, run the gated
promotion, force a promotion, roll back. Checks that the champion / challenger / previous_champion aliases move the
way mlops/README.md says. Runs in a subprocess because mlops/config.py reads its environment at import time."""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("shap")

from conftest import ROOT  # noqa: E402

SCRIPT = r'''
import json
from mlflow.tracking import MlflowClient
from mlops import config, registry, train

task = config.get_task("ip90")
config.setup_mlflow()                       # point MLflow at the temporary store before creating the client
name, client = config.registered_name(task), MlflowClient()
def aliases():
    out = {}
    for a in (config.CHAMPION, config.CHALLENGER, config.PREVIOUS):
        v = registry._version(client, name, a)
        out[a] = int(v.version) if v else None
    return out

steps = {}
steps["v1"] = train.run("ip90", "placeholder", run_name="t1")["version"]
steps["after_first_train"] = aliases()
steps["v2"] = train.run("ip90", "mlops.examples.logreg_trainer:train", run_name="t2", set_champion_if_missing=False)["version"]
steps["after_second_train"] = aliases()
gate = registry.promote("ip90")
steps["gate"] = {"promoted": gate["promoted"], "reason": gate["reason"]}
steps["after_gate"] = aliases()
forced = registry.promote("ip90", force=True)
steps["after_force"] = aliases() if forced["promoted"] else None
registry.rollback("ip90")
steps["after_rollback"] = aliases()
print("RESULT " + json.dumps(steps))
'''


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    env = os.environ | {"MLOPS_STORE_DIR": str(tmp_path_factory.mktemp("store")), "PYTHONPATH": str(ROOT),
                        "MLFLOW_DISABLE_AGENT_HINT": "1", "MLFLOW_ENABLE_TELEMETRY": "false", "DO_NOT_TRACK": "true"}
    env.pop("MLFLOW_TRACKING_URI", None)
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT], env=env, capture_output=True, text=True,
                       timeout=600, cwd=str(tmp_path_factory.mktemp("cwd")))
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert p.returncode == 0 and line, p.stderr[-3000:]
    return json.loads(line[0][7:])


def test_first_model_becomes_champion_and_second_is_challenger(flow):
    assert flow["after_first_train"]["champion"] == 1
    assert flow["after_second_train"]["champion"] == 1 and flow["after_second_train"]["challenger"] == 2


def test_gate_only_moves_champion_when_challenger_wins(flow):
    after = flow["after_gate"]
    if flow["gate"]["promoted"]:
        assert after == {"champion": 2, "challenger": 2, "previous_champion": 1}
    else:
        assert after["champion"] == 1 and after["previous_champion"] is None
    assert "challenger" in flow["gate"]["reason"] or "forced" in flow["gate"]["reason"]


def test_force_promote_then_rollback_restores_previous_champion(flow):
    assert flow["after_force"]["champion"] == 2 and flow["after_force"]["previous_champion"] == 1
    assert flow["after_rollback"]["champion"] == 1 and flow["after_rollback"]["previous_champion"] == 2

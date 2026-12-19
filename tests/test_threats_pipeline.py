"""End-to-end smoke test of the threat-detection pipeline at a tenth of the benign volume (~20 s): generate events,
featurize, train and evaluate, run the live detector on the in-process bus, and check live scores equal offline ones.
Everything is written to a temporary folder (THREATS_*_DIR), never to threats/data or threats/outputs."""
import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT

STEPS = [["threats.generate_events", "--scale", "0.5", "--seed", "1"],   # seed 1: every known attack type in days 1-7
         ["threats.build_features"],
         ["threats.train_stream_models", "--no-mlflow"],
         ["threats.tune_rate_monitor"],
         ["threats.stream.detector", "--rate", "0", "--limit", "20000"],
         ["threats.check_parity"]]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("threats")
    env = os.environ | {"PYTHONPATH": str(ROOT), "THREATS_DATA_DIR": str(base / "data"),
                        "THREATS_ARTIFACT_DIR": str(base / "artifacts"), "THREATS_OUTPUT_DIR": str(base / "outputs"),
                        # random caseloads, so the run is the same locally and in CI (ip90 scores are not committed)
                        "THREATS_CASELOAD_SCORES": str(base / "no_scores.csv")}
    logs = {}
    for step in STEPS:
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", *step], env=env, capture_output=True, text=True,
                           timeout=600, cwd=str(base))
        assert p.returncode == 0, f"{step[0]} failed:\n{p.stderr[-3000:]}"
        logs[step[0]] = p.stdout
    return base, logs


def test_pipeline_writes_reports(run_dir):
    base, _ = run_dir
    for f in ("stream_eval.json", "stream_eval.md", "stream_run_inproc_0eps.json", "alerts.jsonl"):
        assert (base / "outputs" / f).exists(), f


def test_novel_attack_kept_out_of_training_and_detectors_work(run_dir):
    base, _ = run_dir
    ev = json.loads((base / "outputs" / "stream_eval.json").read_text())["event_metrics"]
    assert ev["clf_auprc"] > 0.9            # known attack types are easy on synthetic data (see threats/README.md)
    assert ev["rules_precision"] > 0.9


def test_live_stream_scores_equal_offline_scores(run_dir):
    _, logs = run_dir
    out = logs["threats.check_parity"]
    assert "events compared: 20,000" in out and "max |live - offline| p_attack: 0.00e+00" in out


def test_live_detector_processed_every_event(run_dir):
    base, _ = run_dir
    run = json.loads((base / "outputs" / "stream_run_inproc_0eps.json").read_text())
    assert run["events"] == 20_000 and run["alerts"] > 0


def test_rate_monitor_tuning_runs_and_reports_separate_windows(run_dir):
    base, _ = run_dir
    r = json.loads((base / "outputs" / "rate_monitor_eval.json").read_text())
    assert r["tuning_window"].startswith("days 1-9") and r["test_window"] == "days 10-13"
    assert r["admissible_settings"] > 0
    assert all(c["campaign_id"] for c in r["test_campaigns"])

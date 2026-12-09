"""Real-time threat detector: consume portal events, compute streaming features, score, alert.

Per micro-batch (<= 500 events or 20 ms, whichever comes first):
  decode JSON -> StreamFeaturizer.update (sliding windows) -> rules + LightGBM attack classifier + Isolation Forest
  -> 15-minute de-dup per (type, entity) -> alert to `threat-alerts`; every event also feeds the EWMA RateMonitor for
  distributed attacks. End-to-end latency = decision time - producer timestamp (includes queueing and JSON).

State bootstrap: a real deployment restores featurizer state from a checkpoint/state store. Here it is rebuilt by
replaying the history before the stream start (days 0-9), and the time it takes is reported separately.

    # no broker: producer thread + detector in one process (default)
    python -m threats.stream.detector --rate 5000
    # real Kafka
    python -m threats.stream.detector --bootstrap localhost:9092      # and, in another shell, threats.stream.producer
    # load models from the MLflow registry (champion alias) instead of threats/artifacts/
    python -m threats.stream.detector --model-source mlflow
"""
from __future__ import annotations

import argparse
import json
import threading
import time

import joblib
import numpy as np
import pandas as pd

from threats import config as C
from threats.detection import AlertDeduper, Detector, RateMonitor
from threats.features import FEATURES, StreamFeaturizer
from threats.stream.producer import TOPIC_ALERTS, TOPIC_EVENTS, load_replay, produce
from threats.stream.transport import EOS, InProcessBus, decode, encode, now_ns


def load_bundle(source: str) -> dict:
    if source == "mlflow":
        mlflow, mcfg = C.setup_mlflow()
        clf = mlflow.sklearn.load_model(f"models:/{C.registered_name(mlflow, mcfg, 'event_classifier')}@{mcfg.CHAMPION}")
        iso = mlflow.sklearn.load_model(f"models:/{C.registered_name(mlflow, mcfg, 'event_anomaly')}@{mcfg.CHAMPION}")
        local = joblib.load(C.ARTIFACT_DIR / "stream_models.joblib")  # thresholds live with the run; see README
        return {**local, "clf": clf, "iforest": iso}
    return joblib.load(C.ARTIFACT_DIR / "stream_models.joblib")


def run(bus, rate: float, start_day: int, limit: int | None, model_source: str, in_process: bool,
        max_batch: int = 500, out_dir=None):
    out_dir = out_dir or C.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = json.loads(C.REFERENCE_PATH.read_text())
    det = Detector(load_bundle(model_source))
    feat = StreamFeaturizer(ref)
    rate_mon = RateMonitor()
    known = feat.known

    # ---- state bootstrap ----------------------------------------------------------------------------------------
    t = time.perf_counter()
    hist = load_replay(0, start_day)
    cols = list(hist.columns)
    for row in hist.itertuples(index=False, name=None):
        e = {k: (None if isinstance(v, float) and v != v else v) for k, v in zip(cols, row)}
        feat.update(e)
        rate_mon.update(int(e["ts"]), e["event_type"] == "login" and e["outcome"] == "fail" and e["user_id"] not in known)
    bootstrap_s = time.perf_counter() - t
    print(f"state bootstrap: replayed {len(hist):,} historical events in {bootstrap_s:.1f}s")

    if in_process:
        live = load_replay(start_day, limit=limit)
        th = threading.Thread(target=produce, args=(bus, live, rate), daemon=True)
        th.start()

    dedup = AlertDeduper()
    lat_ms, batch_sizes, proc_ms = [], [], []
    scored_ids, scored_p = [], []
    n_alerts = n_window_alerts = n = 0
    alerts_f = open(out_dir / "alerts.jsonl", "w")
    t_start = None
    done = False
    while not done:
        msgs = bus.poll(TOPIC_EVENTS, max_records=max_batch, timeout_ms=20)
        if not msgs:
            continue
        tb = time.perf_counter()
        if t_start is None:
            t_start = tb
        evs, rows = [], []
        for m in msgs:
            if m == EOS:
                done = True
                continue
            e = decode(m)
            rows.append(feat.update(e))
            evs.append(e)
            for w in rate_mon.update(int(e["ts"]), e["event_type"] == "login" and e["outcome"] == "fail"
                                     and e["user_id"] not in known):
                w.update(alert_type="distributed_login_attack", source="rate_monitor", detected_ns=now_ns())
                bus.send(TOPIC_ALERTS, None, encode(w)); alerts_f.write(json.dumps(w) + "\n"); n_window_alerts += 1
        if not evs:
            continue
        X = pd.DataFrame(np.asarray(rows, dtype=np.float32), columns=FEATURES)
        S = det.score(X)
        for e, (alert, at, src, p, an, rule) in zip(evs, S[["alert", "alert_type", "source", "p_attack", "anomaly", "rule"]].itertuples(index=False, name=None)):
            if alert and dedup.offer(at, e):
                a = dict(event_id=e["event_id"], ts=e["ts"], alert_type=at, source=src, rule=rule if isinstance(rule, str) else None,
                         p_attack=round(float(p), 4), anomaly=round(float(an), 4), user_id=e["user_id"], src_ip=e["src_ip"],
                         event_type=e["event_type"], detected_ns=now_ns())
                bus.send(TOPIC_ALERTS, e["user_id"], encode(a)); alerts_f.write(json.dumps(a) + "\n"); n_alerts += 1
        tdone = now_ns()
        lat_ms.extend((tdone - e["_produced_ns"]) / 1e6 for e in evs)
        proc_ms.append((time.perf_counter() - tb) * 1000)
        batch_sizes.append(len(evs))
        scored_ids.extend(e["event_id"] for e in evs)
        scored_p.extend(S.p_attack.tolist())
        n += len(evs)
        if n % 50_000 < len(evs):
            print(f"  {n:,} events, {n_alerts:,} alerts, p95 latency so far {np.percentile(lat_ms, 95):.1f} ms")
    wall = time.perf_counter() - t_start
    alerts_f.close()
    bus.flush()
    lat = np.array(lat_ms)
    res = dict(transport=type(bus).__name__, target_rate=rate, events=n, wall_s=round(wall, 2),
               throughput_eps=round(n / wall), latency_ms=dict(p50=round(float(np.percentile(lat, 50)), 2),
               p95=round(float(np.percentile(lat, 95)), 2), p99=round(float(np.percentile(lat, 99)), 2),
               max=round(float(lat.max()), 2)),
               mean_batch=round(float(np.mean(batch_sizes)), 1),
               processing_ms_per_batch_p50=round(float(np.percentile(proc_ms, 50)), 2),
               alerts=n_alerts, window_alerts=n_window_alerts, bootstrap_s=round(bootstrap_s, 1),
               bootstrap_events=len(hist))
    pd.DataFrame({"event_id": scored_ids, "p_attack": scored_p}).to_parquet(out_dir / "stream_scores.parquet", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", help="Kafka bootstrap servers; omit to use the in-process bus")
    ap.add_argument("--rate", type=float, default=5000, help="in-process replay rate, events/s (0 = max)")
    ap.add_argument("--start-day", type=int, default=C.TRAIN_DAYS + C.VALID_DAYS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model-source", choices=["local", "mlflow"], default="local")
    ap.add_argument("--tag", default="")
    ap.add_argument("--log-mlflow", action="store_true", help="log latency/throughput as an MLflow run")
    a = ap.parse_args()
    if a.bootstrap:
        from threats.stream.transport import KafkaBus
        bus, inproc = KafkaBus(a.bootstrap, consume_topics=(TOPIC_EVENTS,)), False
    else:
        bus, inproc = InProcessBus(), True
    res = run(bus, a.rate, a.start_day, a.limit, a.model_source, inproc)
    bus.close()
    print(json.dumps(res, indent=2))
    tag = a.tag or (f"inproc_{int(a.rate)}eps" if inproc else "kafka")
    (C.OUTPUT_DIR / f"stream_run_{tag}.json").write_text(json.dumps(res, indent=2))
    if a.log_mlflow:
        mlflow, mcfg = C.setup_mlflow()
        if mlflow is not None:
            C.set_experiment(mlflow, mcfg, "threats_event_detection")
            with mlflow.start_run(run_name=f"stream_run_{tag}"):
                mlflow.set_tags({"mlops.kind": "stream_benchmark", "domain": "security", "data": "synthetic",
                                 "transport": res["transport"]})
                mlflow.log_params({"target_rate": a.rate, "model_source": a.model_source})
                mlflow.log_metrics({"throughput_eps": res["throughput_eps"], "events": res["events"],
                                    "alerts": res["alerts"], "window_alerts": res["window_alerts"],
                                    **{f"latency_{k}_ms": v for k, v in res["latency_ms"].items()}})


if __name__ == "__main__":
    main()

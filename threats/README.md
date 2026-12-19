# threats/: real-time threat detection, email threat detection and attack classifiers

A security module for the healthcare ML platform. It adds what the care-management models do not cover: detecting
attacks **as events arrive** (portal logins, PHI access, claim submissions), detecting **email threats** aimed at a
health plan, and **supervised attack classifiers**. Models are tracked and registered through the platform's MLflow
layer (`mlops/config.py`: same store, same champion/challenger aliases).

> **Everything here is synthetic.** Members and providers come from the platform's mock claims data; all users, IPs,
> devices, geolocations, bank accounts, emails and attacks are generated. The stream is a replay of stored events at a
> controlled rate, not live traffic. Read the "Honest limits" section before quoting any number.

```
 generate_events.py ─► portal_events.parquet (no labels) ─► stream/producer.py ─► topic "portal-events"
                                                                                    │  (Kafka, or in-process bus)
                                                                                    ▼
          stream/detector.py: per micro-batch (≤500 events / 20 ms)
            features.py StreamFeaturizer (sliding windows per IP / user / employee / provider / global)
              ├─ rules.py           8 signatures (stuffing burst, spray, new-context bank change, impossible travel,
              │                     snooping, bulk export, shared bank account, many providers on one IP)
              ├─ LightGBM           6-class attack classifier          (MLflow: threat_event_classifier)
              ├─ Isolation Forest   unsupervised anomaly score         (MLflow: threat_event_anomaly_iforest)
              └─ RateMonitor        EWMA z-score on failed logins to non-existent usernames, 1-min buckets
            ─► 15-min de-dup per (type, entity) ─► topic "threat-alerts" + outputs/alerts.jsonl

 email_threats/generate_emails.py ─► features.py (headers, lookalike domains, URLs, attachments, lexicons) + TF-IDF
                                  ─► model.py logistic regression (MLflow: threat_email_classifier) ─► score_email.py
```

## Quick start

```bash
cd <repo root>
python3 -m venv .venv && .venv/bin/pip install -r threats/requirements.txt
PYTHON=.venv/bin/python bash threats/run_all.sh          # ~4 min: data, training, email model, stream run, parity
```

Individual steps (run from `healthcare_mock_data/`, or set `PYTHONPATH` to it):

| Command | What it does |
|---|---|
| `python -m threats.generate_events --scale 5` | 899,694 events over 14 days, 76 labelled campaigns (`--scale` multiplies benign volume) |
| `python -m threats.build_features` | Replays the stream through the online featurizer → `data/event_features.parquet` |
| `python -m threats.train_stream_models` | Trains classifier + Isolation Forest, evaluates on the test window, registers in MLflow |
| `python -m threats.stream.detector --rate 5000` | Live run: producer thread + detector, in-process bus |
| `python -m threats.stream.detector --bootstrap localhost:9092` + `python -m threats.stream.producer --bootstrap localhost:9092 --rate 5000` | The same over real Kafka |
| `python -m threats.stream.detector --model-source mlflow` | Loads the `champion` models from the MLflow registry |
| `python -m threats.check_parity` | Asserts live stream scores equal offline scores (no train/serve skew) |
| `python -m threats.tune_rate_monitor` | Tunes the RateMonitor on days 1-9, measures it once on days 10-13 (~10 s) |
| `python -m threats.email_threats.select_config` | Compares email model settings by leave-family-out CV on training families (~15 min) |
| `python -m threats.email_threats.train_email` | Email model: 3 evaluation regimes, registers in MLflow |
| `python -m threats.email_threats.score_email --json '{...}'` | Verdict, probability and top reasons for one email |

### Running with a real Kafka broker (not tested in the build environment)

A broker could not be started where this was built, so the Kafka path (`stream/transport.py: KafkaBus`) is written
but unexercised. To try it locally with a single KRaft node:

```bash
docker run -d --name kafka -p 9092:9092 apache/kafka:3.9.1
python -m threats.stream.detector --bootstrap localhost:9092 &      # waits for events
python -m threats.stream.producer --bootstrap localhost:9092 --rate 5000
```
Topics auto-create with one partition, which keeps all state in one consumer (see Scaling).

## Data (synthetic)

| | Count |
|---|---|
| Events, 14 days (2026-11-16 to 11-29) | 899,694 (871,147 benign) |
| Attack events / campaigns | 28,547 / 76 |
| Credential stuffing / password spray / account takeover / insider snooping / fraud-ring billing | 16,954 / 5,616 / 562 / 1,029 / 1,386 events |
| Novel variant, test window only: residential-proxy credential stuffing | 3,000 events, 2 campaigns |
| Emails | 20,450 (14.3k benign, 5 classes, 27 template families + 3 novel families) |

Care managers' caseloads are the high/medium-tier members from `mlops/outputs/scores/ip90_latest.csv`, so "opened a
record outside my caseload" links the security module to the risk models.

Split by time, never shuffled: day 0 burn-in, days 1-7 train, 8-9 validation (all thresholds are chosen here), 10-13 test.

## Results (test window, days 10-13: 229,723 events, 12,880 attack)

Full tables: `outputs/stream_eval.md`, `outputs/email_eval.md`; stream runs: `outputs/stream_run_*.json`.

**Event level**

| Detector | Precision | Recall | AUPRC |
|---|---|---|---|
| Rules only | 0.989 | 0.515 | |
| LightGBM classifier (threshold: validation precision ≥ 0.95) | 0.965 | 0.883 | 0.984 |
| Isolation Forest (top 0.2% of training scores) | 1.000 | 0.057 | 0.956 |
| Combined (any) | 0.959 | 0.883 | |

Recall by attack type (combined): account takeover 1.00, credential stuffing 1.00, fraud ring 1.00, password spray 1.00,
insider snooping 0.90, **residential-proxy stuffing (never trained on) 0.51**.

**Campaign level:** 26 of 26 test campaigns raised an alert. Median time to first alert is under 1 minute for every type
(insider snooping: max 30 s, i.e. after a few record opens).

**RateMonitor, tuned without the test window** (`python -m threats.tune_rate_monitor`, report in
`outputs/rate_monitor_eval.md`): a 180-setting grid was searched on days 1-9 only. Admissible settings raise no alert on
any bucket without attack traffic; among those, the most campaigns flagged and then the fastest first alert win. Chosen:
1-minute buckets, z = 5, EWMA alpha 0.005, at least 5 failures (6 of 8 tuning campaigns: all 5 stuffing campaigns and 1 of 3
password sprays, which are slow enough to blend in; rule R2 covers sprays). Measured once on days 10-13: both novel residential-proxy campaigns were
flagged, **4.5 and 6.5 minutes** after they started, along with all 3 ordinary stuffing campaigns and 1 of 2 sprays.
1 of 101 window alerts fell on a bucket with no attack traffic. (The earlier hand-picked setting had been chosen while
looking at the test window; on the same test it flags 5 of 7 campaigns.)

**Analyst view** (after 15-minute de-dup): 2,267 alerts in 4 days, 81% true, about 105 false alerts a day. 85% of the
false alerts come from the classifier, the rest from R3/R4 (a member's real login right after an attacker's from another
country looks like impossible travel).

**Streaming performance** (one process, 4-CPU cloud VM, in-process bus, JSON encode/decode included):

| Run | Throughput | Latency p50 / p95 / p99 (produce → decision) |
|---|---|---|
| Paced at 5,000 events/s, 229,723 events (two runs) | 5,002-5,003 events/s sustained | p50 39-43 ms, p95 67-69 ms, p99 91-162 ms (p99 varies run to run on a shared VM) |
| Unpaced (as fast as possible) | 10,413 events/s (producer and detector share one Python process) | queueing dominated, not meaningful |

Featurizer alone: ~49,000 events/s single-threaded. State bootstrap (replaying 670k historical events): 14 s.
Parity: live stream scores equal offline scores on all 229,723 events (max difference 0.0).

**Email classifier** (malicious-vs-benign threshold at 1% benign FPR on a validation fold)

| Evaluation | Malicious recall | Benign FPR | Macro F1 |
|---|---|---|---|
| Random split (templates seen in train) | 1.00 | 0.015 | 0.985 |
| Whole template families held out, mean of 5 draws | 1.00 | **0.37 (sd 0.16)** | 0.78 |
| Novel attacks never trained on: quishing / device-code / polished VEC | 1.00 / 1.00 / 1.00 | 0.010 | |

**Experiment: sender-context model (not the champion).** Most of the 0.37 comes from two causes: the model learned that
payment and password words mean an attack, so whole families of new legitimate mail (EFT confirmations, claim status
notices) are flagged, and a threshold set on templates it had already seen is far too low (0.005). Adding
**sender-context features** (topic words multiplied by "not an established, authenticated partner") and stronger
regularisation (C 0.5 → 0.05) was chosen by leave-family-out cross-validation inside the training families
(`python -m threats.email_threats.select_config`, report in `outputs/email_selection.md`; the held-out families were not
used to choose). On the same held-out families it measures:

| Model | Family-held-out benign FPR | Family-held-out recall | Novel: quishing / device-code / polished VEC |
|---|---|---|---|
| Champion (C=0.5, no sender context) | 0.37 (sd 0.16) | 1.00 | 1.00 / 1.00 / 1.00 |
| Experiment (C=0.05 + sender context) | **0.064 (sd 0.11)** | 1.00 | 1.00 / 0.53 / **0.00** |

The experiment is not shipped. It trusts authenticated partners, so polished vendor-compromise (VEC) emails sent from a
real partner's mailbox pass (0 of 150), and novel-attack recall falls from 1.00 to 0.51. Missing an attack costs more
than an extra analyst review, so the champion keeps its higher false-positive rate. A production setup would pair the
lower-noise model with out-of-band verification of every payment change, which is how VEC is stopped in practice
(see `email_threats/RESEARCH.md`). Train it with `EmailModel(C_reg=0.05, use_context=True)`.

## Honest limits

1. **Synthetic separability.** One generator wrote both the attacks and the features that look for them, so known attack
   types are easy (event AUPRC 0.98, campaign recall 26/26). Real traffic is messier. The useful findings are the relative
   ones: rules are precise but miss half the events; the classifier generalises only partly to a new variant (0.51); a
   population-level rate monitor catches what per-entity features cannot; email models break on *new legitimate* mail.
2. **The RateMonitor's test result rests on two campaigns.** It was tuned on days 1-9 only, but the novel variant has just
   2 campaigns in the test window, so "2 of 2" says little about the detection rate on a new distributed attack.
3. **Kafka is untested here.** Latency is measured on the in-process bus. Kafka adds network and batching (`linger_ms=5`,
   `fetch_max_wait_ms=20`), so expect higher numbers.
4. **Isolation Forest is a weak backstop at this alert budget** (recall 0.06). Its AUPRC (0.96) shows that the ranking is
   good; it is kept to surface oddities, not as a primary detector.
5. **Email novel-attack recall is optimistic.** The synthetic quishing, device-code and VEC emails still carry header or
   lexical tells. Real polished VEC from a compromised vendor would not; the sender-context experiment above shows what
   happens once the model learns to trust authenticated senders. See `email_threats/RESEARCH.md`.
6. **Thresholds and the classifier's threshold are stored in `artifacts/stream_models.joblib`.** `--model-source mlflow`
   takes the models from the registry but the thresholds from that file.

## Scaling notes

State is keyed by IP, user, employee and provider at once, so a single consumer works on one partition. To scale out:
re-key into separate topics (per-IP features keyed by IP, per-user by user) and join the feature streams, or move the
windows to Flink / Spark Structured Streaming with RocksDB state. Scoring is micro-batched and stateless, so it
parallelises freely. Featurizer state would be checkpointed instead of rebuilt by replay.

## Files

| Path | Purpose |
|---|---|
| `config.py` | Paths, time split, MLflow wiring (reuses `mlops/config.py`) and registry names |
| `generate_events.py` | Synthetic event stream + campaigns + reference data (caseloads, bank accounts, usernames) |
| `features.py` | `StreamFeaturizer`: 34 sliding-window features, one code path for training and serving |
| `rules.py` | 8 signature rules (vectorised) |
| `detection.py` | `Detector` (rules + classifier + Isolation Forest), `AlertDeduper`, `RateMonitor` |
| `tune_rate_monitor.py` | Grid search for the RateMonitor on days 1-9, one measurement on days 10-13 |
| `train_stream_models.py`, `evaluate.py` | Training, thresholds, event/campaign/alert-level evaluation, MLflow |
| `stream/transport.py`, `producer.py`, `detector.py` | Kafka / in-process transport, replay producer, real-time detector |
| `check_parity.py` | Live-vs-offline score check |
| `email_threats/` | Email corpus generator, features, model, training/evaluation, config selection (`select_config.py`), scoring CLI, `RESEARCH.md` |
| `outputs/` | Evaluation reports, stream run metrics, `alerts.jsonl` |

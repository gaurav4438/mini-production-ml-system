# Mini Production ML System: Real-Time Card Fraud Scoring

An end-to-end production ML system for **financial transaction fraud detection**, built for the
*ML Model Engineering* assignment. It covers leak-free temporal splitting, a
train-only preprocessing pipeline, interpretable baselines plus a tuned LightGBM, cost-optimal
thresholding, a FastAPI service with Pydantic validation and a fallback path, a batch scoring
CLI, empirical latency and throughput profiling, and tiered drift monitoring.

| Headline (hold-out test, last 6 h of data) | Value |
|---|---|
| PR-AUC, LightGBM (95% bootstrap CI) | **0.759** (0.637–0.862) |
| PR-AUC, logistic baseline / rule baseline / prior | 0.692 / 0.365 / 0.001 |
| Recall @ Precision ≥ 0.80 | 0.750 |
| At the chosen threshold (t = 0.029) | precision 0.63 · recall 0.75 · F1 0.68 · 61% of fraud cost avoided |
| `/predict` end-to-end latency, p50 / p95 / p99 | 2.7 / 3.3 / 3.8 ms |
| Batch CLI throughput (427k rows, incl. CSV I/O) | ~73,000 records/s |
| Concept-drift check (simulated) | PR-AUC 0.759 → 0.371, monitor action `RETRAIN` |
| Tests | 43 passing |

Measured on a 2-vCPU Linux container. Full numbers are in `reports/*.json`.

**Requirements:** Python **3.11, 3.12 or 3.13**. Each version was tested in a fresh virtualenv
built from `requirements.txt`, and all three reproduce identical model metrics.

---

## Quickstart

```bash
git clone <this-repo> && cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # or requirements-lock.txt for an exact replica

python -m src.data_pipeline     # downloads the 102 MB ULB dataset, splits it, runs the leakage audit
python -m src.train             # ~3 min: baselines + LightGBM grid, writes artifacts/
python -m src.evaluate          # error analysis of the test split from the saved artifacts
python -m pytest -q             # 43 tests
```

Or run the whole pipeline (data → train → tests → batch → benchmark → drift → report) with
`make all`, which takes about 5 minutes on 2 CPUs. `make` is optional: every target in the Makefile is a
plain `python -m ...` command you can run directly (for example on Windows). The trained artifacts are committed in `artifacts/`, so you
can **serve immediately without training**. Training is needed only to reproduce the results.
The tests need no download either: pipeline tests use synthetic data, and the integrity tests use
the committed `tests/fixtures/golden_sample.csv`.

### Online API

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000      # docs at http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"fallback_available":true,"model_version":"fraud-lgbm-1.0.0",...}

curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "transaction_id": "tx_demo_001", "Time": 151972, "Amount": 57.73,
  "V1": -6.62, "V2": 3.84, "V3": -6.32, "V4": 1.84, "V5": -2.48, "V6": -1.89, "V7": -3.82,
  "V8": 0.61, "V9": -1.48, "V10": -4.87, "V11": 3.36, "V12": -5.97, "V13": 0.05,
  "V14": -8.72, "V15": 0.78, "V16": -3.94, "V17": -7.16, "V18": -2.43, "V19": 0.24,
  "V20": -0.95, "V21": 1.64, "V22": 0.04, "V23": 0.28, "V24": 0.79, "V25": 0.06,
  "V26": 0.15, "V27": -2.04, "V28": 1.41 }'
# (a real fraud from the hold-out test set, rounded to 2 dp)
# {"transaction_id":"tx_demo_001","fraud_score":0.9613,"is_fraud":true,"decision":"REVIEW",
#  "threshold":0.0288,"scoring_path":"model","model_version":"fraud-lgbm-1.0.0","warnings":[],...}

# Malformed input returns a structured 422 instead of a crash:
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"transaction_id":"x","Amount":-5,"foo":1}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | `ok`, or `degraded` when serving from the fallback rule |
| `GET /metadata` | model version, threshold, threshold policy, fallback rule |
| `POST /predict` | score one transaction |
| `POST /predict/batch` | score 1 to 1,000 transactions per call |

Missing `V*` / `Time` values are imputed with the **training** median and reported in `warnings`.
Values outside the training range are clipped and reported. `Amount` is never imputed.
Set `FRAUD_FORCE_FALLBACK=1` to start the service in degraded (rule-only) mode. If even the
fallback rule cannot be loaded, the service still starts and answers every request with a structured
`503`, so callers can apply their own default instead of timing out.

### Batch scoring

```bash
python -m serving.predict_batch --input data/processed/unseen_unlabeled.csv --output outputs/scores.csv
```

The output has one row per input row: `transaction_id, status, fraud_score, is_fraud, decision,
scoring_path, warnings`. Rows with an invalid `Amount` get `status=REJECTED` and no score.
Exit codes: `0` ok, `2` input or schema error, `3` scoring failure.

### Profiling and monitoring

```bash
python -m serving.benchmark                       # starts uvicorn, writes reports/benchmark.json
python -m monitoring.drift --current data/processed/test.csv                          # natural window
python -m monitoring.drift --current data/processed/test.csv --simulate-shift         # data incident
python -m monitoring.drift --current data/processed/test.csv --simulate-concept-drift # concept drift
python -m monitoring.drift --current logs/predictions.jsonl --out drift_request_log.json  # API request log
python -m monitoring.shift_impact                 # model and fallback quality under the incident
```

The monitor reads either a transactions CSV or the API's own request log (`logs/predictions.jsonl`,
written by the service), and prints one action: `NONE`, `INVESTIGATE`, `RETRAIN_REVIEW`, `RETRAIN`
or `PAGE_ONCALL`. If the window has a `Class` label column, it also runs the concept-drift (Tier 4) check.

### Rebuilding the PDF report

```bash
python reports/build_report.py --student-id 2025EM1200007 --name "Gaurav Kumar Singh" \
       --repo-url https://github.com/gaurav4438/mini-production-ml-system
```

All numbers in the PDF are read from `reports/*.json`, so the report always matches the code.

---

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.txt            pinned direct dependencies
├── requirements-lock.txt       full lock: every package incl. transitive, exact versions
├── pytest.ini                  test configuration
├── Makefile                    make data | train | test | serve | batch | benchmark | drift | report | all
├── data/raw/                   creditcard.csv (downloaded; git-ignored)
├── artifacts/                  preprocessor.joblib, model.joblib, fallback_rule.json,
│                               model_card.json, reference_profile.json, baseline_logreg.joblib
├── src/
│   ├── config.py               feature contract, split policy, business costs
│   ├── data_pipeline.py        ingestion, validation, time-cutoff split, leakage audit
│   ├── features.py             FeatureBuilder, RangeClipper, preprocessing Pipeline
│   ├── train.py                baselines, LightGBM search, threshold tuning, export
│   └── evaluate.py             PR-AUC, Recall@Precision, cost model, plots
├── serving/
│   ├── app.py                  FastAPI service
│   ├── schemas.py              Pydantic request/response contracts
│   ├── model_service.py        artifact loading, compiled scoring path, fallback
│   ├── predict_batch.py        batch CLI
│   └── benchmark.py            latency/throughput profiling + robustness probe
├── monitoring/
│   ├── drift.py                tiered monitor: data quality, score drift, PSI + KS, concept drift
│   ├── shift_impact.py         model + fallback quality under a simulated incident
│   └── day_shift.py            documents the day-1 → day-2 covariate shift
├── tests/                      43 tests: schemas, API, pipeline, inference integrity, monitoring
└── reports/                    metrics JSON, figures, report builder, bundled fonts
```

## Design decisions (short version; see the PDF for details)

* **Reproducibility**: LightGBM runs with `deterministic=True`. Clean runs on Python 3.11, 3.12 and 3.13
  give identical metrics, and the golden-sample scores match to 0.0.
* **Split**: strict time cut-offs (70/15/15 of the 48-hour timeline). Ties at a cut-off can never
  straddle two partitions. Raw `Time` is *not* a feature; only cyclic hour-of-day is used.
* **Leakage audit**: temporal order, ID overlap, and duplicate feature vectors between train and
  test (896 test rows share a vector with train, all legitimate micro-payments, 0 frauds).
  The scaler statistics are asserted to equal the train statistics. The audit also detects one
  leak no downstream code can remove: the data provider fitted the PCA behind V1–V28 on all
  48 hours (|mean| 4e-12 and |corr| 2e-11 over the full file vs 0.32 and 0.10 on train). It is
  reported as a residual risk rather than hidden.
* **Imbalance**: `scale_pos_weight` ∈ {1, 23.3 = √ratio, 541.8 = ratio} was searched. Weighting
  *hurt* validation PR-AUC (best: 0.856 unweighted, 0.828 at 23.3, 0.813 at 541.8), so the final
  model is unweighted and the imbalance is handled by the decision threshold, chosen on business cost
  (missed fraud = amount + €15, false alarm = €5). The raw cost minimum sat directly below a single
  validation fraud, so we use the geometric midpoint of the thresholds within 10% of the minimum
  cost (t = 0.029). No oversampling is used.
* **Serving**: the sklearn Pipeline is the source of truth. At startup its fitted parameters are
  compiled into a NumPy path (≈10 ms → 0.1 ms per row, both measured by `serving/benchmark.py`), and
  equivalence is asserted at load time and in the tests.
* **Monitoring**: the PCA features shift sharply between day 1 and day 2 (V1 PSI ≈ 1.0) while the
  score distribution barely moves (PSI 0.02) and PR-AUC holds. Feature PSI alone would trigger
  retraining every day, so the monitor is tiered: data quality pages on-call, output drift triggers
  a retrain review, feature drift is for investigation only, and a label-based check (Tier 4)
  triggers retraining when PR-AUC or recall actually drops.

## Data

The ULB *Credit Card Fraud Detection* dataset (Dal Pozzolo et al.): 284,807 European card
transactions over 2 days in September 2013, with 492 frauds. Features V1–V28 are PCA components
(anonymised by the provider). It is fetched from a public GitHub mirror of the Kaggle file, and
`data_pipeline.py` verifies the row and fraud counts after download.

If the mirror is ever unavailable, download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), place it at
`data/raw/creditcard.csv`, and run `python -m src.data_pipeline --no-fetch`.

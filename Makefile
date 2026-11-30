PY ?= python

.PHONY: setup data train test serve batch benchmark drift report all

setup:      ## install pinned dependencies
	$(PY) -m pip install -r requirements.txt

data:       ## download + leak-free temporal split + leakage audit
	$(PY) -m src.data_pipeline

train:      ## baselines, LightGBM search, threshold tuning, artifacts
	$(PY) -m src.train
	$(PY) -m src.evaluate

test:       ## unit + integration tests
	$(PY) -m pytest -q

serve:      ## online REST API on :8000
	$(PY) -m uvicorn serving.app:app --host 0.0.0.0 --port 8000

batch:      ## batch-score the unseen hold-out file
	$(PY) -m serving.predict_batch --input data/processed/unseen_unlabeled.csv --output outputs/scores.csv

benchmark:  ## latency percentiles, throughput, robustness probe
	$(PY) -m serving.benchmark

drift:      ## tiered drift checks: natural windows, simulated incident + concept drift, API request log
	$(PY) -m monitoring.drift --current data/processed/val.csv --out drift_val.json
	$(PY) -m monitoring.drift --current data/processed/test.csv --out drift_test.json
	$(PY) -m monitoring.drift --current data/processed/test.csv --simulate-shift
	$(PY) -m monitoring.drift --current data/processed/test.csv --simulate-concept-drift
	-$(PY) -m monitoring.drift --current logs/predictions.jsonl --out drift_request_log.json
	$(PY) -m monitoring.shift_impact
	$(PY) -m monitoring.day_shift

report:     ## rebuild figures + PDF report from the JSON results
	$(PY) reports/diagrams/draw_architecture.py
	$(PY) reports/build_report.py

all: data train test batch benchmark drift report

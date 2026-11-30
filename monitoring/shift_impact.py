"""How much does the simulated incident hurt the model, and how good is the fallback?

Run:  python -m monitoring.shift_impact   -> reports/shift_impact.json
"""
import json

import pandas as pd

from monitoring.drift import simulate_shift
from serving.model_service import ModelService
from src import evaluate as ev
from src.config import DATA_DIR, RAW_INPUT_FEATURES, REPORT_DIR, TARGET

KEYS = ["pr_auc", "recall", "precision", "f1_fraud", "tp", "fp", "fn", "cost_saving_pct"]


def main():
    svc = ModelService.load()
    te = pd.read_csv(DATA_DIR / "processed" / "test.csv")
    out = {}
    for name, d in [("test_clean", te), ("test_simulated_shift", simulate_shift(te))]:
        s = svc.score_array(d[RAW_INPUT_FEATURES].to_numpy(float))["fraud_score"]
        m = {**ev.ranking_metrics(d[TARGET], s), **ev.metrics_at_threshold(d[TARGET], s, te["Amount"], svc.threshold)}
        out[name] = {k: m[k] for k in KEYS}
    svc.force_fallback = True
    r = svc.score_array(te[RAW_INPUT_FEATURES].to_numpy(float))
    m = ev.metrics_at_threshold(te[TARGET], r["fraud_score"], te["Amount"], r["threshold"])
    out["fallback_rule_on_test"] = {k: m[k] for k in KEYS if k in m}
    (REPORT_DIR / "shift_impact.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

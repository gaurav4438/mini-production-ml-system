"""Monitoring logic: PSI maths, tier decisions, concept check and log ingestion."""
import json

import numpy as np
import pandas as pd

from monitoring.drift import (
    build_reference_profile, concept_check, drift_report, load_window, psi,
)
from src.config import MODEL_FEATURES, RAW_INPUT_FEATURES


def _features(n=4000, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(shift, 1, size=(n, len(MODEL_FEATURES))), columns=MODEL_FEATURES)


def _profile():
    ref = _features(seed=1)
    scores = np.random.default_rng(2).beta(1, 50, len(ref))
    imp = {c: 1 / len(MODEL_FEATURES) for c in MODEL_FEATURES}
    return build_reference_profile(ref, scores, threshold=0.05, importance=imp), scores


def test_psi_is_zero_for_identical_and_large_for_shifted():
    p = np.array([0.1] * 10)
    assert psi(p, p) == 0
    assert psi(p, np.array([0.55] + [0.05] * 9)) > 0.25


def test_stable_window_needs_no_action():
    prof, scores = _profile()
    rep = drift_report(prof, _features(seed=3), scores)
    assert rep["action"] == "NONE" and not rep["tier1_data_quality_alerts"]
    assert rep["score_psi"] < 0.1


def test_missing_value_spike_pages_oncall():
    prof, scores = _profile()
    cur = _features(seed=3)
    cur.loc[cur.sample(frac=0.05, random_state=0).index, "V3"] = np.nan
    rep = drift_report(prof, cur, scores)
    assert rep["action"] == "PAGE_ONCALL"
    assert any("V3" in a for a in rep["tier1_data_quality_alerts"])


def test_input_shift_is_investigated_not_retrained():
    prof, scores = _profile()
    rep = drift_report(prof, _features(seed=3, shift=0.5), scores)
    assert len(rep["tier3_features_drifted"]) == len(MODEL_FEATURES)
    assert rep["action"] == "INVESTIGATE"


def test_score_shift_triggers_retrain_review():
    prof, scores = _profile()
    rep = drift_report(prof, _features(seed=3), scores * 3)
    assert rep["tier2_model_output_alerts"] and rep["action"] == "RETRAIN_REVIEW"


def test_concept_check():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(4000)]
    good = concept_check(y, np.r_[rng.uniform(0.5, 1, 40), rng.uniform(0, 0.4, 4000)], 0.45, 0.85)
    assert good["evaluated"] and not good["alerts"]
    bad = concept_check(y, rng.uniform(0, 1, len(y)), 0.45, 0.85)
    assert any("pr_auc" in a for a in bad["alerts"])
    few = concept_check(np.r_[np.ones(5), np.zeros(100)], rng.uniform(0, 1, 105), 0.45, 0.85)
    assert few["evaluated"] is False
    prof, scores = _profile()
    assert drift_report(prof, _features(seed=3), scores, concept=bad)["action"] == "RETRAIN"


def test_load_window_reads_api_request_log(tmp_path, golden):
    log = tmp_path / "predictions.jsonl"
    with log.open("w") as f:
        for r in golden.drop(columns="expected_score").head(5).to_dict("records"):
            f.write(json.dumps({"ts": 0, **r, "fraud_score": 0.1, "is_fraud": False}) + "\n")
    df = load_window(log)
    assert len(df) == 5 and set(RAW_INPUT_FEATURES) <= set(df.columns)

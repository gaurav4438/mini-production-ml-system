"""Tiered drift monitoring against a training reference profile.

Run:  python -m monitoring.drift --current data/processed/test.csv
      python -m monitoring.drift --current data/processed/test.csv --simulate-shift

The reference profile (artifacts/reference_profile.json) is written by train.py
from the TRAINING split only: per-feature decile edges and proportions, a 5,000-row
sample for KS tests, missing rates, model gain importances, the training score
distribution and the training alert rate at the production threshold.

Why tiered (report §5.3): on this dataset the PCA features shift sharply at the
day boundary (V1 PSI ~1.0 between day 1 and day 2) while the model's score
distribution and PR-AUC stay stable. A monitor that retrains on raw feature PSI
would fire every day. So:
  Tier 1  DATA QUALITY   -> page on-call   (missing-rate jump, clipped-value rate)
  Tier 2  MODEL OUTPUT   -> retrain review (score PSI, alert-rate ratio)
  Tier 3  INPUT DRIFT    -> dashboard/WARN (per-feature PSI + KS; escalated only
                                            for the top-5 most important features)
  Tier 4  CONCEPT DRIFT  -> retrain        (PR-AUC / recall on windows whose chargeback
                                            labels have arrived; needs >= 30 labelled frauds)

Input windows can be a CSV of transactions (optionally with the `Class` label) or
the API's own request log, logs/predictions.jsonl.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, MODEL_FEATURES, REPORT_DIR, SEED

log = logging.getLogger("drift")

PSI_WARN, PSI_ALERT = 0.10, 0.25          # industry-standard PSI bands
KS_D_ALERT, KS_P_ALERT = 0.10, 0.01       # need BOTH a large effect and significance
MISSING_JUMP_ALERT = 0.02                 # +2 percentage points missing vs. reference
CLIPPED_ROWS_ALERT = 0.01                 # >1% of rows outside training range
ALERT_RATE_BAND = (0.5, 2.0)              # flagged-share ratio vs. reference
TOP_K_IMPORTANT = 5
PR_AUC_DECAY_ALERT = 0.80                 # labelled PR-AUC < 80% of the validation PR-AUC
RECALL_FLOOR = 0.60                       # recall at the production threshold
MIN_LABELLED_FRAUDS = 30                  # below this, T4 is not evaluated (too noisy)
EPS = 1e-6


def _edges(x: np.ndarray, bins: int = 10) -> list[float]:
    qs = np.unique(np.quantile(x[~np.isnan(x)], np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    return qs.tolist()


def _props(x: np.ndarray, edges) -> np.ndarray:
    counts, _ = np.histogram(x[~np.isnan(x)], bins=np.asarray(edges))
    return counts / max(counts.sum(), 1)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None); a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference_profile(features: pd.DataFrame, scores: np.ndarray, threshold: float,
                            importance: dict[str, float], n_sample: int = 5000) -> dict:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(features), size=min(n_sample, len(features)), replace=False)
    prof = {"features": {}, "importance": importance, "threshold": threshold}
    for col in MODEL_FEATURES:
        x = features[col].to_numpy(dtype=float)
        edges = _edges(x)
        prof["features"][col] = {"edges": edges, "props": _props(x, edges).tolist(),
                                 "sample": np.round(x[idx], 6).tolist(),
                                 "missing_rate": float(np.isnan(x).mean())}
    s = np.asarray(scores, dtype=float)
    s_edges = _edges(s, bins=20)
    prof["score"] = {"edges": s_edges, "props": _props(s, s_edges).tolist(),
                     "mean": float(s.mean()), "alert_rate": float((s >= threshold).mean())}
    return prof


def concept_check(labels: np.ndarray, scores: np.ndarray, threshold: float, baseline_pr_auc: float) -> dict:
    """Tier 4: model quality on a window whose ground-truth labels have arrived."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(labels).astype(int); s = np.asarray(scores, dtype=float)
    n_fraud = int(y.sum())
    if n_fraud < MIN_LABELLED_FRAUDS:
        return {"evaluated": False, "labelled_frauds": n_fraud,
                "reason": f"fewer than {MIN_LABELLED_FRAUDS} labelled frauds"}
    pr_auc = float(average_precision_score(y, s))
    recall = float(((s >= threshold) & (y == 1)).sum() / n_fraud)
    alerts = []
    if pr_auc < PR_AUC_DECAY_ALERT * baseline_pr_auc:
        alerts.append(f"pr_auc={pr_auc:.3f}<{PR_AUC_DECAY_ALERT:.0%} of val {baseline_pr_auc:.3f}")
    if recall < RECALL_FLOOR:
        alerts.append(f"recall={recall:.3f}<{RECALL_FLOOR}")
    return {"evaluated": True, "labelled_frauds": n_fraud, "pr_auc": round(pr_auc, 4),
            "pr_auc_floor": round(PR_AUC_DECAY_ALERT * baseline_pr_auc, 4),
            "recall_at_threshold": round(recall, 4), "recall_floor": RECALL_FLOOR, "alerts": alerts}


def drift_report(profile: dict, features: pd.DataFrame, scores: np.ndarray | None = None,
                 clipped_row_rate: float | None = None, concept: dict | None = None) -> dict:
    imp = profile.get("importance", {})
    top = set(sorted(imp, key=imp.get, reverse=True)[:TOP_K_IMPORTANT])
    rows = []
    for col, ref in profile["features"].items():
        x = features[col].to_numpy(dtype=float)
        p = psi(np.asarray(ref["props"]), _props(x, ref["edges"]))
        ks = ks_2samp(np.asarray(ref["sample"]), x[~np.isnan(x)])
        drifted = p >= PSI_ALERT or (ks.statistic >= KS_D_ALERT and ks.pvalue < KS_P_ALERT)
        status = "DRIFT" if drifted else "WARN" if p >= PSI_WARN else "OK"
        miss = float(np.isnan(x).mean())
        rows.append({"feature": col, "importance": round(imp.get(col, 0.0), 4), "top_feature": col in top,
                     "psi": round(p, 4), "ks_d": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                     "missing_rate": round(miss, 4), "missing_jump": round(miss - ref["missing_rate"], 4),
                     "status": status})

    # Tier 1: data quality
    dq = [f"missing_rate:{r['feature']}+{100 * r['missing_jump']:.1f}pp" for r in rows
          if r["missing_jump"] >= MISSING_JUMP_ALERT]
    if clipped_row_rate is not None and clipped_row_rate >= CLIPPED_ROWS_ALERT:
        dq.append(f"clipped_rows:{100 * clipped_row_rate:.1f}%")
    # Tier 3: input drift
    drifted = [r["feature"] for r in rows if r["status"] == "DRIFT"]
    top_drifted = [r["feature"] for r in rows if r["status"] == "DRIFT" and r["top_feature"]]
    out = {
        "tier1_data_quality_alerts": dq,
        "tier3_features_drifted": drifted,
        "tier3_top_features_drifted": top_drifted,
        "importance_weighted_psi": round(sum(r["importance"] * r["psi"] for r in rows), 4),
        "features": rows,
    }
    # Tier 2: model output
    t2 = []
    if scores is not None:
        s = np.asarray(scores, dtype=float)
        sp = psi(np.asarray(profile["score"]["props"]), _props(s, profile["score"]["edges"]))
        ar = float((s >= profile["threshold"]).mean())
        ratio = ar / max(profile["score"]["alert_rate"], EPS)
        out.update({"score_psi": round(sp, 4), "alert_rate_ref": round(profile["score"]["alert_rate"], 5),
                    "alert_rate_cur": round(ar, 5), "alert_rate_ratio": round(ratio, 3)})
        if sp >= PSI_ALERT:
            t2.append(f"score_psi={sp:.3f}")
        if not (ALERT_RATE_BAND[0] <= ratio <= ALERT_RATE_BAND[1]):
            t2.append(f"alert_rate_ratio={ratio:.2f}")
        out["score_status"] = "ALERT" if t2 else "WARN" if sp >= PSI_WARN else "OK"
    out["tier2_model_output_alerts"] = t2
    # Tier 4: concept drift (only when labels are available for the window)
    out["tier4_concept"] = concept or {"evaluated": False, "reason": "no labels in window"}
    t4 = out["tier4_concept"].get("alerts", [])
    # Priority: broken data first (metrics computed on broken data are untrustworthy),
    # then confirmed quality loss, then output drift, then input drift.
    out["action"] = ("PAGE_ONCALL" if dq else
                     "RETRAIN" if t4 else
                     "RETRAIN_REVIEW" if t2 else
                     "INVESTIGATE" if top_drifted else "NONE")
    return out


def simulate_shift(raw: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Synthetic incident: amounts grow 1.8x, a PCA component shifts (+0.8 on V4)
    and an upstream bug blanks 5% of V3. Used to prove the tiers fire."""
    rng = np.random.default_rng(seed)
    d = raw.copy()
    d["Amount"] = d["Amount"] * 1.8
    d["V4"] = d["V4"] + 0.8
    d.loc[rng.random(len(d)) < 0.05, "V3"] = np.nan
    return d


def simulate_concept_drift(raw: pd.DataFrame, frac: float = 0.5, seed: int = SEED) -> pd.DataFrame:
    """Synthetic concept drift: half of the (labelled) frauds now copy the V1..V28
    profile of randomly chosen legitimate transactions, i.e. fraudsters mimic normal
    behaviour. P(y|x) changes while P(x) barely moves (only ~26 of 42k rows change),
    so only the label-based Tier 4 can see it."""
    from src.config import PCA_FEATURES, TARGET

    rng = np.random.default_rng(seed)
    d = raw.copy()
    fraud_idx = d.index[d[TARGET] == 1]
    chosen = rng.choice(fraud_idx, size=int(len(fraud_idx) * frac), replace=False)
    donors = rng.choice(d.index[d[TARGET] == 0], size=len(chosen), replace=False)
    d.loc[chosen, PCA_FEATURES] = d.loc[donors, PCA_FEATURES].to_numpy()
    return d


def load_window(path) -> pd.DataFrame:
    """Read a monitoring window: a transactions CSV or the API request log (JSON lines)."""
    from src.config import RAW_INPUT_FEATURES

    path = str(path)
    df = pd.read_json(path, lines=True) if path.endswith(".jsonl") else pd.read_csv(path)
    missing = [c for c in RAW_INPUT_FEATURES if c not in df.columns]
    if len(missing) == len(RAW_INPUT_FEATURES):
        raise ValueError(f"{path} contains none of the model input columns")
    return df.reindex(columns=list(df.columns) + missing)


def run(current: pd.DataFrame) -> dict:
    from serving.model_service import ModelService
    from src.config import RAW_INPUT_FEATURES, TARGET
    from src.features import FeatureBuilder

    profile = json.loads((ARTIFACT_DIR / "reference_profile.json").read_text())
    feats = FeatureBuilder().transform(current)
    svc = ModelService.load()
    r = svc.score_array(current[RAW_INPUT_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float))
    clipped = float(np.mean([any(w.startswith("clipped") for w in ws) for ws in r["warnings"]]))
    concept = None
    if TARGET in current.columns:
        concept = concept_check(current[TARGET].to_numpy(), r["fraud_score"], svc.threshold,
                                float(svc.card.get("val_pr_auc", np.nan)))
    rep = drift_report(profile, feats, r["fraud_score"], clipped_row_rate=clipped, concept=concept)
    rep["window_rows"] = int(len(current))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", required=True,
                    help="current window: transactions CSV (optionally with Class labels) or logs/predictions.jsonl")
    ap.add_argument("--simulate-shift", action="store_true", help="inject a data-quality + covariate incident")
    ap.add_argument("--simulate-concept-drift", action="store_true", help="half the frauds mimic legit behaviour")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    raw = load_window(args.current)
    if args.simulate_shift:
        raw = simulate_shift(raw)
    if args.simulate_concept_drift:
        raw = simulate_concept_drift(raw)
    rep = run(raw)
    name = args.out or ("drift_simulated.json" if args.simulate_shift else
                        "drift_concept.json" if args.simulate_concept_drift else "drift_current.json")
    (REPORT_DIR / name).write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

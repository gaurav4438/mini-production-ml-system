"""Train baselines + class-weighted LightGBM, tune the decision threshold on the
validation split by business cost, evaluate ONCE on the hold-out test split,
and export production artifacts.

Run:  python -m src.train
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from monitoring.drift import build_reference_profile
from src import evaluate as ev
from src.config import (
    ARTIFACT_DIR, CHARGEBACK_FEE, DATA_DIR, FIG_DIR, FP_REVIEW_COST, ID_COL, MODEL_FEATURES,
    MODEL_VERSION, PCA_FEATURES, RAW_INPUT_FEATURES, REPORT_DIR, ROOT, SEED, TARGET,
)
from src.features import FeatureBuilder, build_preprocessor

log = logging.getLogger("train")
PROCESSED = DATA_DIR / "processed"


def load_splits():
    return {k: pd.read_csv(PROCESSED / f"{k}.csv") for k in ("train", "val", "test")}


# ------------------------------------------------------------------ heuristic rule
def fit_heuristic_rule(train: pd.DataFrame) -> dict:
    """Single-feature threshold rule learned on TRAIN ONLY. Interpretable baseline
    and the production fallback if the model cannot score."""
    y = train[TARGET].to_numpy()
    best = None
    for col in PCA_FEATURES:
        x = train[col].to_numpy()
        for sign in (1, -1):  # sign=-1 means "low values are risky"
            ap = average_precision_score(y, sign * x)
            if best is None or ap > best[0]:
                best = (ap, col, sign)
    _, col, sign = best
    x = sign * train[col].to_numpy()
    cands = np.quantile(x, np.linspace(0.990, 0.9999, 400))
    f1s = [f1_score(y, (x >= c).astype(int), zero_division=0) for c in cands]
    cut = float(cands[int(np.argmax(f1s))])
    flagged = x >= cut
    return {
        "feature": col,
        "direction": "less_than" if sign == -1 else "greater_than",
        "threshold": float(sign * cut),
        # Scores the fallback returns = empirical fraud rate of each bucket on train.
        "score_if_flagged": float(y[flagged].mean()),
        "score_if_not_flagged": float(y[~flagged].mean()),
        "train_median": float(train[col].median()),
        "prior_fraud_rate": float(y.mean()),
    }


def apply_rule(rule: dict, raw: pd.DataFrame) -> np.ndarray:
    x = pd.to_numeric(raw[rule["feature"]], errors="coerce").fillna(rule["train_median"]).to_numpy()
    flagged = x < rule["threshold"] if rule["direction"] == "less_than" else x > rule["threshold"]
    return np.where(flagged, rule["score_if_flagged"], rule["score_if_not_flagged"])


# ------------------------------------------------------------------ model search
def tune_logreg(Xtr, ytr, Xva, yva):
    best = None
    for C in (0.01, 0.1, 1.0):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        log.info("logreg C=%s val PR-AUC=%.4f", C, ap)
        if best is None or ap > best[0]:
            best = (ap, C, m)
    return best


def tune_lgbm(Xtr, ytr, Xva, yva):
    neg_pos = float((ytr == 0).sum() / (ytr == 1).sum())
    grid = {
        "num_leaves": [15, 31],
        "min_child_samples": [20, 100],
        "scale_pos_weight": [1.0, round(np.sqrt(neg_pos), 1), round(neg_pos, 1)],
    }
    trials = []
    best = None
    for nl, mcs, spw in itertools.product(*grid.values()):
        m = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=nl, min_child_samples=mcs,
            scale_pos_weight=spw, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, n_jobs=2, verbose=-1,
            deterministic=True, force_row_wise=True,  # bit-reproducible across runs
        )
        t0 = time.perf_counter()
        m.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, eval_metric="average_precision",
              callbacks=[lgb.early_stopping(150, verbose=False)])
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        trials.append({"num_leaves": nl, "min_child_samples": mcs, "scale_pos_weight": float(spw),
                       "best_iteration": int(m.best_iteration_), "val_pr_auc": round(ap, 4),
                       "fit_seconds": round(time.perf_counter() - t0, 1)})
        log.info("lgbm %s", trials[-1])
        if best is None or ap > best[0]:
            best = (ap, trials[-1], m)
    return best, trials, neg_pos


def main():
    t_start = time.perf_counter()
    ARTIFACT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = load_splits()
    tr, va, te = s["train"], s["val"], s["test"]
    ytr, yva, yte = (d[TARGET].to_numpy() for d in (tr, va, te))

    # ---- Leakage safeguard: fit preprocessing on TRAIN ONLY, transform the rest.
    pre = build_preprocessor()
    Xtr = pre.fit_transform(tr[RAW_INPUT_FEATURES])
    Xva = pre.transform(va[RAW_INPUT_FEATURES])
    Xte = pre.transform(te[RAW_INPUT_FEATURES])
    train_feat = FeatureBuilder().transform(tr[RAW_INPUT_FEATURES])
    assert np.allclose(pre.named_steps["scale"].mean_,
                       pre.named_steps["impute"].transform(
                           pre.named_steps["clip"].transform(train_feat)).mean(axis=0)), \
        "scaler statistics do not come from the training split"

    # ---- Baselines
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    rule = fit_heuristic_rule(tr)
    log.info("heuristic rule: %s", rule)
    lr_ap, lr_C, logreg = tune_logreg(Xtr, ytr, Xva, yva)
    (lgb_ap, lgb_cfg, model), trials, neg_pos = tune_lgbm(Xtr, ytr, Xva, yva)

    scores_val = {
        "Prior (dummy)": dummy.predict_proba(Xva)[:, 1],
        f"Rule: {rule['feature']} {'<' if rule['direction']=='less_than' else '>'} {rule['threshold']:.2f}": apply_rule(rule, va),
        "Logistic (balanced)": logreg.predict_proba(Xva)[:, 1],
        "LightGBM (tuned)": model.predict_proba(Xva)[:, 1],
    }
    scores_test = {
        k: f for k, f in zip(scores_val, [
            dummy.predict_proba(Xte)[:, 1], apply_rule(rule, te),
            logreg.predict_proba(Xte)[:, 1], model.predict_proba(Xte)[:, 1]])
    }

    # ---- Thresholds chosen on VALIDATION ONLY (cost-minimising), then frozen.
    results, selections = {}, {}
    for name in scores_val:
        pv, pt = scores_val[name], scores_test[name]
        if name.startswith("Rule"):
            thr = float(rule["score_if_flagged"])  # rule is binary: flag == score_if_flagged
        else:
            sel = ev.best_cost_threshold(yva, pv, va["Amount"])
            thr = sel["threshold"]
            selections[name] = sel
        results[name] = {
            "val": {**ev.ranking_metrics(yva, pv), **ev.metrics_at_threshold(yva, pv, va["Amount"], thr)},
            "test": {**ev.ranking_metrics(yte, pt), **ev.metrics_at_threshold(yte, pt, te["Amount"], thr)},
        }
    lgb_name = "LightGBM (tuned)"
    thr = results[lgb_name]["val"]["threshold"]
    ci = ev.bootstrap_pr_auc(yte, scores_test[lgb_name])
    results[lgb_name]["test"]["pr_auc_95ci"] = ci
    ci_lr = ev.bootstrap_pr_auc(yte, scores_test["Logistic (balanced)"])
    results["Logistic (balanced)"]["test"]["pr_auc_95ci"] = ci_lr

    # ---- Plots
    ev.plot_pr_curves({k: (yte, v) for k, v in scores_test.items()}, FIG_DIR / "pr_curves_test.png")
    ev.plot_cost_curve(yva, scores_val[lgb_name], va["Amount"], selections[lgb_name],
                       FIG_DIR / "cost_curve_val.png", "Expected cost vs threshold (validation, LightGBM)")
    # Sensitivity: how would test metrics look at the raw arg-min threshold instead?
    raw_thr = selections[lgb_name]["argmin_threshold"]
    sensitivity = {
        "chosen": ev.metrics_at_threshold(yte, scores_test[lgb_name], te["Amount"], thr),
        "raw_argmin": ev.metrics_at_threshold(yte, scores_test[lgb_name], te["Amount"], raw_thr),
    }
    imp = pd.Series(model.booster_.feature_importance("gain"), index=MODEL_FEATURES).sort_values(ascending=False)

    # ---- Artifacts
    joblib.dump(pre, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(model, ARTIFACT_DIR / "model.joblib")
    joblib.dump(logreg, ARTIFACT_DIR / "baseline_logreg.joblib")
    (ARTIFACT_DIR / "fallback_rule.json").write_text(json.dumps(rule, indent=2))
    gain = model.booster_.feature_importance("gain")
    importance = dict(zip(MODEL_FEATURES, (gain / gain.sum()).round(5).tolist()))
    profile = build_reference_profile(train_feat, model.predict_proba(Xtr)[:, 1], thr, importance)
    (ARTIFACT_DIR / "reference_profile.json").write_text(json.dumps(profile))
    data_hash = hashlib.sha256((ROOT / "data/raw/creditcard.csv").read_bytes()).hexdigest()
    card = {
        "model_version": MODEL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM binary classifier; class weight (scale_pos_weight) searched on validation; imbalance handled by cost-optimal threshold",
        "hyperparameters": {**lgb_cfg, "learning_rate": 0.03},
        "decision_threshold": thr,
        "threshold_policy": f"geometric midpoint of the validation thresholds within 10% of min expected cost (FN = amount + EUR {CHARGEBACK_FEE}, FP = EUR {FP_REVIEW_COST})",
        "raw_input_features": RAW_INPUT_FEATURES,
        "model_features": MODEL_FEATURES,
        "training_rows": int(len(tr)), "training_frauds": int(ytr.sum()),
        "dataset_sha256": data_hash,
        "val_pr_auc": results[lgb_name]["val"]["pr_auc"],
        "test_pr_auc": results[lgb_name]["test"]["pr_auc"],
        "python": platform.python_version(), "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
    }
    (ARTIFACT_DIR / "model_card.json").write_text(json.dumps(card, indent=2))

    # Golden sample: frozen inputs + expected scores, used by tests to prove the
    # serialized artifacts reproduce training-time predictions exactly.
    fx = ROOT / "tests" / "fixtures"; fx.mkdir(parents=True, exist_ok=True)
    gold = pd.concat([te[te[TARGET] == 1].head(20), te[te[TARGET] == 0].sample(30, random_state=SEED)])
    gold = gold[[ID_COL, *RAW_INPUT_FEATURES]].copy()
    gold["expected_score"] = model.predict_proba(pre.transform(gold[RAW_INPUT_FEATURES]))[:, 1]
    gold.to_csv(fx / "golden_sample.csv", index=False)

    metrics = {
        "results": results, "lgbm_trials": trials, "neg_pos_ratio": neg_pos,
        "logreg_best_C": lr_C, "heuristic_rule": rule, "chosen_threshold": thr,
        "threshold_selection": selections, "threshold_sensitivity_test": sensitivity,
        "feature_importance_gain_top10": imp.head(10).round(1).to_dict(),
        "train_seconds_total": round(time.perf_counter() - t_start, 1),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    t = results[lgb_name]["test"]
    log.info("TEST LightGBM: PR-AUC=%.4f CI=%s R@P0.8=%.3f F1=%.3f cost saving=%.1f%%",
             t["pr_auc"], ci, t["recall_at_precision_0.80"], t["f1_fraud"], t["cost_saving_pct"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()

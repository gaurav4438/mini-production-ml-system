"""Metric calculations, business-cost analysis and evaluation plots.

Why these metrics: with ~0.13-0.18% fraud, accuracy is meaningless (predicting
"never fraud" scores 99.8%). We use
  * PR-AUC (average precision): threshold-free ranking quality on the rare class;
  * Recall @ Precision >= 0.80: "how much fraud do we catch if 4 of every 5 alerts
    must be real?" - the operating constraint of a review team;
  * F1 (fraud class) and F1-macro at the chosen threshold;
  * Expected EUR cost: FN = amount + chargeback fee, FP = review cost. The
    production threshold is the one that minimises this on the validation split.
ROC-AUC is reported for reference only; it is optimistic under heavy imbalance.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src.config import CHARGEBACK_FEE, FP_REVIEW_COST, TARGET_PRECISION


def recall_at_precision(y, p, target: float = TARGET_PRECISION) -> tuple[float, float]:
    """Highest recall achievable with precision >= target, and the threshold for it."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = prec[:-1] >= target
    if not ok.any():
        return 0.0, float("nan")
    i = np.argmax(np.where(ok, rec[:-1], -1))
    return float(rec[i]), float(thr[i])


def expected_cost(y, p, amount, thr: float) -> float:
    y = np.asarray(y); pred = np.asarray(p) >= thr; amount = np.asarray(amount)
    fn = (y == 1) & ~pred
    fp = (y == 0) & pred
    return float((amount[fn] + CHARGEBACK_FEE).sum() + FP_REVIEW_COST * fp.sum())


THRESHOLD_GRID = np.geomspace(1e-3, 0.999, 1000)  # log-spaced: scores of rare-class models live near 0
NEAR_OPTIMAL_TOL = 0.10                            # thresholds within 10% of the minimum cost


def cost_curve(y, p, amount, thresholds=None):
    """Expected cost for every threshold, vectorised with one sort (O(n log n))."""
    t = THRESHOLD_GRID if thresholds is None else np.asarray(thresholds)
    y = np.asarray(y); p = np.asarray(p); a = np.asarray(amount, dtype=float)
    order = np.argsort(p); ps = p[order]
    below = np.searchsorted(ps, t, side="left")              # rows with score < t (predicted legit)
    fn_cost = np.concatenate([[0.0], np.cumsum(((a + CHARGEBACK_FEE) * y)[order])])[below]
    neg = (1 - y)[order]
    fp = neg.sum() - np.concatenate([[0.0], np.cumsum(neg)])[below]
    return t, fn_cost + FP_REVIEW_COST * fp


def best_cost_threshold(y, p, amount) -> dict:
    """Margin-aware cost-optimal threshold.

    The raw arg-min on ~56 validation frauds can sit right below a single fraud's
    score (a cliff: one more miss = +EUR 250). Instead we take the contiguous range
    of thresholds whose cost is within 10% of the minimum and choose its geometric
    midpoint, so the operating point has margin on both sides.
    """
    t, c = cost_curve(y, p, amount)
    i_min = int(np.argmin(c))
    ok = c <= c[i_min] * (1 + NEAR_OPTIMAL_TOL)
    lo = i_min
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i_min
    while hi < len(t) - 1 and ok[hi + 1]:
        hi += 1
    chosen = float(np.sqrt(t[lo] * t[hi]))
    return {"threshold": chosen, "argmin_threshold": float(t[i_min]), "min_cost": float(c[i_min]),
            "near_optimal_range": [float(t[lo]), float(t[hi])],
            "cost_at_threshold": float(cost_curve(y, p, amount, [chosen])[1][0])}


def metrics_at_threshold(y, p, amount, thr: float) -> dict:
    y = np.asarray(y); pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    no_model_cost = float((np.asarray(amount)[y == 1] + CHARGEBACK_FEE).sum())
    cost = expected_cost(y, p, amount, thr)
    caught_amount = float(np.asarray(amount)[(y == 1) & (pred == 1)].sum())
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_fraud": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alerts_per_10k": float(10_000 * pred.mean()),
        "expected_cost_eur": cost,
        "no_model_cost_eur": no_model_cost,
        "cost_saving_pct": float(100 * (1 - cost / no_model_cost)) if no_model_cost else 0.0,
        "fraud_amount_caught_eur": caught_amount,
    }


def ranking_metrics(y, p) -> dict:
    r_at_p, thr_at_p = recall_at_precision(y, p)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        f"recall_at_precision_{TARGET_PRECISION:.2f}": r_at_p,
        "threshold_for_target_precision": thr_at_p,
    }


def bootstrap_pr_auc(y, p, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI for PR-AUC (important: the test set has only ~50 frauds)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ----------------------------------------------------------------------- plots
def plot_pr_curves(curves: dict, path, title="Precision-Recall (test split)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=200)
    colors = ["#9AA0A6", "#E8A33D", "#4C78A8", "#1B7F5B"]
    for (name, (y, p)), c in zip(curves.items(), colors):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.step(rec, prec, where="post", lw=1.8, color=c,
                label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(TARGET_PRECISION, ls="--", lw=0.8, color="#B3261E")
    ax.text(0.01, TARGET_PRECISION + 0.015, "precision target 0.80", fontsize=7, color="#B3261E")
    ax.set_xlabel("Recall (share of frauds caught)"); ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_cost_curve(y, p, amount, sel: dict, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, c = cost_curve(y, p, amount)
    fig, ax = plt.subplots(figsize=(6.2, 2.9), dpi=200)
    lo, hi = sel["near_optimal_range"]
    ax.axvspan(lo, hi, color="#1B7F5B", alpha=0.10, lw=0)
    ax.plot(t, c, color="#1B7F5B", lw=1.6)
    ax.axvline(sel["argmin_threshold"], ls=":", color="#5F6B7A", lw=1)
    ax.axvline(sel["threshold"], ls="--", color="#B3261E", lw=1.1)
    ymax = c.max()
    ax.text(sel["argmin_threshold"] * 1.08, ymax * 0.55, f"raw arg-min\nt={sel['argmin_threshold']:.3f}",
            fontsize=6.5, color="#5F6B7A")
    ax.text(sel["threshold"] * 0.92, ymax * 0.80, f"chosen t={sel['threshold']:.3f}", fontsize=7,
            color="#B3261E", ha="right")
    ax.text(lo * 0.93, ymax * 0.30, "within 10%\nof min cost", fontsize=6.5, color="#1B7F5B",
            ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Decision threshold on fraud score (log scale)"); ax.set_ylabel("Expected cost (EUR)")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------- CLI
def error_analysis() -> dict:
    """Re-score the hold-out test split from the SERIALIZED artifacts and analyse the errors."""
    import json

    import pandas as pd

    from serving.model_service import ModelService
    from src.config import DATA_DIR, RAW_INPUT_FEATURES, REPORT_DIR, TARGET

    svc = ModelService.load()
    te = pd.read_csv(DATA_DIR / "processed" / "test.csv")
    s = svc.score_array(te[RAW_INPUT_FEATURES].to_numpy(float))["fraud_score"]
    te = te.assign(score=s, flagged=s >= svc.threshold)
    fr = te[te[TARGET] == 1]
    missed = fr[~fr["flagged"]].sort_values("Amount", ascending=False)
    fp = te[(te[TARGET] == 0) & te["flagged"]]
    out = {
        "threshold": svc.threshold,
        "frauds": int(len(fr)), "caught": int(fr["flagged"].sum()), "missed": int(len(missed)),
        "fraud_amount_total": round(float(fr["Amount"].sum()), 2),
        "fraud_amount_missed": round(float(missed["Amount"].sum()), 2),
        "largest_missed": missed[["transaction_id", "Amount", "score"]].head(5).round(5).to_dict("records"),
        "missed_score_median": round(float(missed["score"].median()), 5),
        "false_positives": int(len(fp)),
        "false_positive_amount_median": round(float(fp["Amount"].median()), 2),
        "confusion_matrix": {"tp": int(fr["flagged"].sum()), "fn": int(len(missed)),
                             "fp": int(len(fp)), "tn": int(((te[TARGET] == 0) & ~te["flagged"]).sum())},
    }
    (REPORT_DIR / "error_analysis.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(error_analysis(), indent=2))

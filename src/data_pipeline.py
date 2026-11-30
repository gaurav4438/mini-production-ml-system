"""Ingestion, validation, leak-free temporal split and leakage audit.

Run:  python -m src.data_pipeline
Writes data/processed/{train,val,test}.csv and reports/split_summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import urllib.request

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR, DATA_URL, EXPECTED_FRAUDS, EXPECTED_ROWS, ID_COL, PCA_FEATURES, RAW_CSV,
    RAW_INPUT_FEATURES, REPORT_DIR, TARGET, TRAIN_FRAC, VAL_FRAC,
)

log = logging.getLogger("data_pipeline")
PROCESSED = DATA_DIR / "processed"


# --------------------------------------------------------------------------- ingest
def fetch_raw(force: bool = False) -> None:
    """Download the public ULB credit-card dataset if it is not present."""
    if RAW_CSV.exists() and not force:
        log.info("raw data present at %s", RAW_CSV)
        return
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, RAW_CSV)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    missing = set(RAW_INPUT_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"raw file is missing columns: {sorted(missing)}")
    if len(df) != EXPECTED_ROWS or int(df[TARGET].sum()) != EXPECTED_FRAUDS:
        raise ValueError(
            f"unexpected dataset shape: rows={len(df)} frauds={int(df[TARGET].sum())}"
        )
    # Stable record id = original row position (the file is already time-ordered).
    df.insert(0, ID_COL, [f"tx_{i:06d}" for i in range(len(df))])
    return df


# --------------------------------------------------------------------------- split
def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Strict time-cutoff split: train < t1 <= val < t2 <= test. No shuffling.

    Cut-offs are chosen on the *time value* (not row index) so transactions that
    share a timestamp can never straddle two partitions.
    """
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    t1 = df["Time"].quantile(TRAIN_FRAC)
    t2 = df["Time"].quantile(TRAIN_FRAC + VAL_FRAC)
    splits = {
        "train": df[df["Time"] < t1],
        "val": df[(df["Time"] >= t1) & (df["Time"] < t2)],
        "test": df[df["Time"] >= t2],
    }
    # Exact duplicate rows inside TRAIN only would over-weight those points.
    # Val/test are left untouched so they reflect real traffic.
    feat_cols = RAW_INPUT_FEATURES + [TARGET]
    before = len(splits["train"])
    splits["train"] = splits["train"].drop_duplicates(subset=feat_cols)
    log.info("dropped %d exact duplicates from train", before - len(splits["train"]))
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


def _row_hashes(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in RAW_INPUT_FEATURES if c != "Time"]
    return pd.Series(
        [hashlib.md5(row.tobytes()).hexdigest() for row in df[cols].round(6).to_numpy()],
        index=df.index,
    )


def _pca_signature(df: pd.DataFrame) -> tuple[float, float]:
    """Largest |mean| and largest |pairwise correlation| of V1..V28 in `df`.
    PCA output is exactly centred and uncorrelated on the data the PCA was fitted on."""
    corr = df[PCA_FEATURES].corr().to_numpy(copy=True)
    np.fill_diagonal(corr, 0.0)
    return float(df[PCA_FEATURES].mean().abs().max()), float(np.abs(corr).max())


def upstream_pca_audit(raw: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Residual leakage we cannot remove: did the DATA PROVIDER fit its PCA on all 48 h?

    If V1..V28 are exactly centred/uncorrelated over the full file but not over the
    training window, the provider's PCA saw the validation/test period. Every user of
    this dataset inherits that; we report it rather than hide it (it is not a hard
    failure because no downstream choice can undo it)."""
    m_full, c_full = _pca_signature(raw)
    m_tr, c_tr = _pca_signature(train)
    return {
        "upstream_pca_fitted_on_full_period": bool(m_full < 1e-6 and c_full < 1e-6 and (m_tr > 1e-3 or c_tr > 1e-3)),
        "pca_max_abs_mean_full": m_full, "pca_max_abs_mean_train": m_tr,
        "pca_max_abs_corr_full": c_full, "pca_max_abs_corr_train": c_tr,
    }


def leakage_audit(splits: dict[str, pd.DataFrame], raw: pd.DataFrame | None = None) -> dict:
    """Machine-checkable leakage audit. Raises if a hard rule is violated."""
    tr, va, te = splits["train"], splits["val"], splits["test"]
    # Same feature vector (ignoring time) appearing in train and test would let
    # the model "remember" a test answer. Count them and how many are frauds.
    dup_mask = _row_hashes(te).isin(set(_row_hashes(tr)))
    audit = {
        "train_time_max": float(tr["Time"].max()),
        "val_time_min": float(va["Time"].min()),
        "val_time_max": float(va["Time"].max()),
        "test_time_min": float(te["Time"].min()),
        "temporal_order_ok": bool(
            tr["Time"].max() < va["Time"].min() and va["Time"].max() < te["Time"].min()
        ),
        "id_overlap": len(set(tr[ID_COL]) & set(va[ID_COL]))
        + len(set(tr[ID_COL]) & set(te[ID_COL]))
        + len(set(va[ID_COL]) & set(te[ID_COL])),
        "test_rows_with_train_duplicate_vector": int(dup_mask.sum()),
        "frauds_among_duplicated_test_rows": int(te.loc[dup_mask, TARGET].sum()),
        "raw_time_used_as_feature": False,  # enforced by config.MODEL_FEATURES
    }
    if raw is not None:
        audit.update(upstream_pca_audit(raw, tr))
    if not audit["temporal_order_ok"] or audit["id_overlap"]:
        raise AssertionError(f"leakage audit failed: {audit}")
    return audit


def summarize(splits: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, d in splits.items():
        out[name] = {
            "rows": int(len(d)),
            "frauds": int(d[TARGET].sum()),
            "fraud_rate_pct": round(100 * d[TARGET].mean(), 4),
            "time_start_h": round(d["Time"].min() / 3600, 2),
            "time_end_h": round(d["Time"].max() / 3600, 2),
        }
    return out


def run(fetch: bool = True) -> dict[str, pd.DataFrame]:
    if fetch:
        fetch_raw()
    df = load_raw()
    splits = temporal_split(df)
    audit = leakage_audit(splits, raw=df)
    summary = {"splits": summarize(splits), "leakage_audit": audit}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(PROCESSED / f"{name}.csv", index=False)
    # An "unseen" unlabeled file for the batch scorer demo.
    splits["test"].drop(columns=[TARGET]).to_csv(PROCESSED / "unseen_unlabeled.csv", index=False)
    (REPORT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("split summary: %s", json.dumps(summary["splits"]))
    log.info("leakage audit: %s", json.dumps(audit))
    return splits


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--no-fetch", action="store_true", help="do not try to download data")
    args = p.parse_args()
    run(fetch=not args.no_fetch)

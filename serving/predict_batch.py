"""Production-style batch scoring CLI.

Example:
  python -m serving.predict_batch \
      --input data/processed/unseen_unlabeled.csv \
      --output outputs/scores.csv

Behaviour
  * validates the file schema up front (exit code 2 if required columns are missing)
  * streams the file in chunks and scores each chunk vectorized via ModelService
  * rows with an invalid Amount (missing, negative, > 1e6) are written with
    status=REJECTED and no score - they never silently get a default score
  * +-inf / non-numeric feature values become NaN -> train-median imputation (warned)
  * writes one output row per input row, keyed by the record id
  * logs progress + a final JSON summary (rows, rejected, flagged, records/sec)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from serving.model_service import ModelService
from src.config import AMOUNT_MAX, ID_COL, RAW_INPUT_FEATURES

log = logging.getLogger("predict_batch")
OUT_COLS = [ID_COL, "status", "fraud_score", "is_fraud", "decision", "scoring_path", "warnings"]


def validate_header(cols: list[str], id_col: str) -> None:
    missing = [c for c in [id_col, "Amount"] if c not in cols]
    if missing:
        raise SystemExit(_fail(2, f"input is missing required columns: {missing}"))
    absent = [c for c in RAW_INPUT_FEATURES if c not in cols]
    if len(absent) > 14:
        raise SystemExit(_fail(2, f"{len(absent)} feature columns absent; refusing to score"))
    if absent:
        log.warning("columns absent from file, will be imputed: %s", absent)


def _fail(code: int, msg: str) -> int:
    log.error(msg)
    return code


def score_chunk(svc: ModelService, chunk: pd.DataFrame, id_col: str) -> pd.DataFrame:
    feats = chunk.reindex(columns=RAW_INPUT_FEATURES)
    feats = feats.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    amount = feats["Amount"]
    bad = amount.isna() | (amount < 0) | (amount > AMOUNT_MAX)
    out = pd.DataFrame({ID_COL: chunk[id_col].astype(str).to_numpy()}, index=chunk.index)
    out["status"] = np.where(bad, "REJECTED", "SCORED")
    for c in OUT_COLS[2:]:
        out[c] = None
    if (~bad).any():
        res = svc.score_frame(feats[~bad])
        res["warnings"] = res["warnings"].map(lambda w: ";".join(w))
        out.loc[~bad, OUT_COLS[2:]] = res[OUT_COLS[2:]].to_numpy()
    out.loc[bad, "warnings"] = "invalid_amount"
    return out


def run(input_path: Path, output_path: Path, id_col: str = ID_COL, chunk_size: int = 50_000) -> dict:
    t0 = time.perf_counter()
    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    validate_header(header, id_col)
    svc = ModelService.load()
    log.info("loaded model %s (model_ready=%s)", svc.model_version, svc.model_ready)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = n_rej = n_flag = 0
    paths = set()
    t_score = 0.0
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size, dtype={id_col: str})):
        ts = time.perf_counter()
        out = score_chunk(svc, chunk, id_col)
        t_score += time.perf_counter() - ts
        out.to_csv(output_path, mode="w" if i == 0 else "a", header=(i == 0), index=False)
        n += len(out); n_rej += int((out["status"] == "REJECTED").sum())
        n_flag += int((out["is_fraud"] == True).sum())  # noqa: E712
        paths |= set(out["scoring_path"].dropna())
        log.info("chunk %d: %d rows scored (running total %d)", i, len(out), n)
    elapsed = time.perf_counter() - t0
    summary = {
        "input": str(input_path), "output": str(output_path), "rows": n, "rejected": n_rej,
        "flagged_for_review": n_flag, "scoring_paths": sorted(paths),
        "elapsed_s_end_to_end": round(elapsed, 3),
        "records_per_s_end_to_end": round(n / elapsed, 1),
        "records_per_s_scoring_only": round(n / t_score, 1) if t_score else None,
        "model_version": svc.model_version,
    }
    log.info("SUMMARY %s", json.dumps(summary))
    return summary


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--id-col", default=ID_COL)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args(argv)
    if not a.input.exists():
        return _fail(2, f"input file not found: {a.input}")
    try:
        run(a.input, a.output, a.id_col, a.chunk_size)
    except SystemExit as e:
        return int(e.code)
    except Exception:  # noqa: BLE001
        log.exception("batch scoring failed")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

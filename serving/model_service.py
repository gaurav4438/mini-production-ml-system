"""Model loading is separated from scoring.

`ModelService.load()` reads the serialized artifacts once at start-up;
`ModelService.score_array()` / `score_frame()` are pure, vectorized functions used
by BOTH the REST API and the batch CLI, so online and offline scores are identical.

Latency note: the fitted sklearn Pipeline (artifacts/preprocessor.joblib) is the
source of truth, but pandas overhead makes it ~11 ms for a single row. At load
time we therefore "compile" its fitted parameters (train min/max clip bounds,
train medians, scaler mean/scale) into a NumPy fast path. Exact equivalence with
the Pipeline is asserted at load and in tests/test_inference_integrity.py.

Graceful degradation (report §5.4):
  1. model path      - compiled preprocessing + LightGBM booster
  2. fallback_rule   - train-fitted single-feature rule if the model failed to
                       load OR raises / returns non-finite scores
  3. hard failure    - only if even the rule artifact is unusable -> API returns 503
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, MODEL_FEATURES, MODEL_VERSION, RAW_INPUT_FEATURES
from src.features import SECONDS_PER_DAY

log = logging.getLogger("model_service")

_RAW_IDX = {c: i for i, c in enumerate(RAW_INPUT_FEATURES)}
_MISSING_NAMES = np.array(RAW_INPUT_FEATURES[:-1])  # Time, V1..V28 (Amount is never imputed)
_FEAT_NAMES = np.array(MODEL_FEATURES)


class CompiledPreprocessor:
    """NumPy re-implementation of the fitted FeatureBuilder->RangeClipper->Imputer->Scaler."""

    def __init__(self, pipe):
        clip, imp, scale = pipe.named_steps["clip"], pipe.named_steps["impute"], pipe.named_steps["scale"]
        assert list(clip.feature_names_in_) == MODEL_FEATURES
        self.lower = clip.lower_.to_numpy(dtype=float)
        self.upper = clip.upper_.to_numpy(dtype=float)
        self.median = imp.statistics_.astype(float)
        self.mean = scale.mean_.astype(float)
        self.scale = scale.scale_.astype(float)

    @staticmethod
    def build_features(raw: np.ndarray) -> np.ndarray:
        t, v, amount = raw[:, 0], raw[:, 1:29], raw[:, 29]
        angle = 2 * np.pi * np.mod(t, SECONDS_PER_DAY) / SECONDS_PER_DAY
        with np.errstate(invalid="ignore"):
            log_amount = np.log1p(np.clip(amount, 0, None))
        return np.column_stack([v, log_amount, np.sin(angle), np.cos(angle)])

    def transform(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = self.build_features(raw)
        with np.errstate(invalid="ignore"):
            oor = (f < self.lower) | (f > self.upper)
        f = np.clip(f, self.lower, self.upper)
        f = np.where(np.isnan(f), self.median, f)
        return (f - self.mean) / self.scale, oor


@dataclass
class ModelService:
    preprocessor: object | None
    model: object | None
    rule: dict
    card: dict
    threshold: float
    compiled: CompiledPreprocessor | None = None
    model_version: str = MODEL_VERSION
    force_fallback: bool = False
    load_errors: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifact_dir: Path = ARTIFACT_DIR) -> "ModelService":
        errors = []
        rule = json.loads((artifact_dir / "fallback_rule.json").read_text())  # must exist
        try:
            card = json.loads((artifact_dir / "model_card.json").read_text())
        except Exception as e:  # noqa: BLE001
            errors.append(f"model_card: {e}"); card = {}
        pre = model = compiled = None
        try:
            pre = joblib.load(artifact_dir / "preprocessor.joblib")
            model = joblib.load(artifact_dir / "model.joblib")
            compiled = CompiledPreprocessor(pre)
            cls._self_check(pre, compiled)
        except Exception as e:  # noqa: BLE001
            errors.append(f"model: {e}")
            log.error("model artifacts failed to load, serving fallback rule only: %s", e)
            pre = model = compiled = None
        return cls(
            preprocessor=pre, model=model, rule=rule, card=card, compiled=compiled,
            threshold=float(card.get("decision_threshold", 0.5)),
            model_version=card.get("model_version", MODEL_VERSION),
            force_fallback=os.getenv("FRAUD_FORCE_FALLBACK", "0") == "1",
            load_errors=errors,
        )

    @staticmethod
    def _self_check(pre, compiled: CompiledPreprocessor) -> None:
        """Refuse to start the fast path if it disagrees with the fitted Pipeline."""
        rng = np.random.default_rng(0)
        raw = rng.normal(0, 3, size=(64, len(RAW_INPUT_FEATURES)))
        raw[:, 0] = rng.uniform(0, 172_800, 64); raw[:, -1] = rng.lognormal(3, 1.5, 64)
        raw[rng.random(raw.shape) < 0.05] = np.nan; raw[:, -1] = np.abs(np.nan_to_num(raw[:, -1], nan=1.0))
        raw[0, 5] = 1e6  # outlier
        ref = pre.transform(pd.DataFrame(raw, columns=RAW_INPUT_FEATURES)).to_numpy()
        fast, _ = compiled.transform(raw)
        if not np.allclose(ref, fast, atol=1e-9):
            raise RuntimeError("compiled preprocessor disagrees with fitted pipeline")

    @property
    def model_ready(self) -> bool:
        return self.model is not None and self.compiled is not None and not self.force_fallback

    # ------------------------------------------------------------------ scoring
    def _rule_scores(self, raw: np.ndarray) -> np.ndarray:
        r = self.rule
        x = raw[:, _RAW_IDX[r["feature"]]]
        x = np.where(np.isnan(x), r["train_median"], x)
        flagged = x < r["threshold"] if r["direction"] == "less_than" else x > r["threshold"]
        return np.where(flagged, r["score_if_flagged"], r["score_if_not_flagged"])

    def score_array(self, raw: np.ndarray) -> dict:
        """raw: float array (n, 30) in RAW_INPUT_FEATURES order, NaN = missing."""
        raw = np.asarray(raw, dtype=float)
        path, scores, oor = "model", None, None
        if self.model_ready:
            try:
                X, oor = self.compiled.transform(raw)
                scores = self.model.booster_.predict(X, num_threads=1)
                if not np.isfinite(scores).all():
                    raise ValueError("non-finite model output")
            except Exception as e:  # noqa: BLE001
                log.exception("model scoring failed, using fallback rule: %s", e)
                scores = None
        if scores is None:
            path, scores = "fallback_rule", self._rule_scores(raw)
            if oor is None and self.compiled is not None:
                _, oor = self.compiled.transform(raw)
        thr = self.threshold if path == "model" else self.rule["score_if_flagged"]
        is_fraud = scores >= thr
        # Per-row warnings: imputed inputs and values clipped to the training range.
        miss = np.isnan(raw[:, :-1])
        warns: list[list[str]] = [[] for _ in range(len(raw))]
        for i in np.flatnonzero(miss.any(axis=1)):
            warns[i].append("imputed_train_median:" + ",".join(_MISSING_NAMES[miss[i]]))
        if oor is not None:
            for i in np.flatnonzero(oor.any(axis=1)):
                warns[i].append("clipped_to_train_range:" + ",".join(_FEAT_NAMES[oor[i]]))
        return {"fraud_score": scores.astype(float), "is_fraud": is_fraud,
                "decision": np.where(is_fraud, "REVIEW", "APPROVE"), "threshold": float(thr),
                "scoring_path": path, "warnings": warns}

    def score_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """DataFrame wrapper; columns missing entirely are treated as NaN."""
        arr = raw.reindex(columns=RAW_INPUT_FEATURES).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        r = self.score_array(arr)
        return pd.DataFrame(r, index=raw.index)

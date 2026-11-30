"""Preprocessing components shared by training AND serving.

The same fitted `Pipeline` object is serialized to artifacts/preprocessor.joblib
and loaded by the API and batch scorer, so there is exactly one implementation of
every transformation (no train/serve skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_FEATURES, PCA_FEATURES

SECONDS_PER_DAY = 86_400


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless feature engineering: raw columns -> model feature space.

    * `log_amount` = log1p(Amount): the amount is heavily right-skewed.
    * `hour_sin` / `hour_cos`: cyclic encoding of time-of-day derived from `Time`.
      The raw `Time` counter itself is dropped (see config.MODEL_FEATURES).
    Missing inputs stay NaN here and are imputed later by a train-fitted imputer.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=X.index)
        for col in PCA_FEATURES:
            out[col] = pd.to_numeric(X.get(col, np.nan), errors="coerce")
        amount = pd.to_numeric(X.get("Amount", np.nan), errors="coerce")
        out["log_amount"] = np.log1p(amount.clip(lower=0))
        t = pd.to_numeric(X.get("Time", np.nan), errors="coerce")
        angle = 2 * np.pi * (t % SECONDS_PER_DAY) / SECONDS_PER_DAY
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        return out[MODEL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_FEATURES)


class RangeClipper(BaseEstimator, TransformerMixin):
    """Clip every feature to the [min, max] range seen in the TRAINING data.

    Protects the linear baseline (and any downstream maths) from absurd inputs
    such as 1e9. Tree models are unaffected inside the observed range because
    they can only split on observed values.
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.lower_ = X.min(skipna=True)
        self.upper_ = X.max(skipna=True)
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def out_of_range(self, X: pd.DataFrame) -> pd.DataFrame:
        """Boolean mask of values outside the training range (for warnings/monitoring)."""
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return (X.lt(self.lower_, axis=1) | X.gt(self.upper_, axis=1)).fillna(False)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def build_preprocessor() -> Pipeline:
    """Unfitted preprocessing pipeline. MUST only ever be `.fit` on the train split."""
    pipe = Pipeline(
        steps=[
            ("features", FeatureBuilder()),
            ("clip", RangeClipper()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    pipe.set_output(transform="pandas")
    return pipe

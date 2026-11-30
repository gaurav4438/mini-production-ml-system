import numpy as np
import pandas as pd

from src.config import ID_COL, MODEL_FEATURES, PCA_FEATURES, RAW_INPUT_FEATURES, TARGET
from src.data_pipeline import leakage_audit, temporal_split
from src.features import FeatureBuilder, build_preprocessor


def _synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_FEATURES)
    df["Time"] = np.sort(rng.uniform(0, 172_800, n)).round()
    df["Amount"] = rng.lognormal(3, 1, n)
    df[TARGET] = (rng.random(n) < 0.01).astype(int)
    df.insert(0, ID_COL, [f"tx_{i}" for i in range(n)])
    return df


def test_temporal_split_has_no_overlap():
    s = temporal_split(_synthetic().sample(frac=1, random_state=1))  # shuffled input
    assert s["train"]["Time"].max() < s["val"]["Time"].min()
    assert s["val"]["Time"].max() < s["test"]["Time"].min()
    audit = leakage_audit(s)
    assert audit["temporal_order_ok"] and audit["id_overlap"] == 0


def test_preprocessor_statistics_come_from_train_only():
    s = temporal_split(_synthetic())
    tr, te = s["train"].copy(), s["test"].copy()
    te["V1"] += 50  # make test very different
    pre = build_preprocessor().fit(tr[RAW_INPUT_FEATURES])
    means = pd.Series(pre.named_steps["scale"].mean_, index=MODEL_FEATURES)
    assert abs(means["V1"] - tr["V1"].mean()) < 1e-9
    # Clip bounds also come from train, so the shifted test values are clipped.
    assert pre.named_steps["clip"].upper_["V1"] == tr["V1"].max()


def test_feature_builder_cyclic_hour_and_log_amount():
    df = pd.DataFrame({"Time": [0, 21_600, 86_400], "Amount": [0, np.e - 1, 0], **{c: [0.0] * 3 for c in PCA_FEATURES}})
    f = FeatureBuilder().transform(df)
    assert np.allclose(f["hour_sin"], [0, 1, 0], atol=1e-12)   # midnight, 6am, next midnight
    assert np.allclose(f["log_amount"], [0, 1, 0])
    assert "Time" not in f.columns


def test_imputer_handles_missing_inputs():
    s = temporal_split(_synthetic())
    pre = build_preprocessor().fit(s["train"][RAW_INPUT_FEATURES])
    x = s["test"][RAW_INPUT_FEATURES].head(5).copy()
    x.loc[:, ["V3", "Time"]] = np.nan
    assert np.isfinite(pre.transform(x).to_numpy()).all()


def test_upstream_pca_audit_detects_pca_fitted_on_full_period():
    from sklearn.decomposition import PCA
    from src.data_pipeline import upstream_pca_audit

    rng = np.random.default_rng(0)
    n = 3000
    base = rng.normal(size=(n, 28)) @ rng.normal(size=(28, 28))
    base[n // 2:] += 0.8                    # the later period looks different
    cut = int(0.7 * n)
    for fit_rows, expect in ((slice(None), True), (slice(0, cut), False)):
        pca = PCA(n_components=28).fit(base[fit_rows])
        df = pd.DataFrame(pca.transform(base), columns=PCA_FEATURES)
        assert upstream_pca_audit(df, df.iloc[:cut])["upstream_pca_fitted_on_full_period"] is expect

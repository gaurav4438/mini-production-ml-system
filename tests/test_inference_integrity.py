"""The serialized artifacts must reproduce training-time predictions exactly,
and the API, batch CLI and sklearn Pipeline must all agree."""
import numpy as np
import pandas as pd

from serving import predict_batch
from serving.model_service import ModelService
from src.config import RAW_INPUT_FEATURES


def test_artifacts_reproduce_training_scores(golden):
    svc = ModelService.load()
    got = svc.score_frame(golden)["fraud_score"].to_numpy()
    assert np.allclose(got, golden["expected_score"], atol=1e-12)


def test_compiled_fast_path_matches_sklearn_pipeline(golden):
    svc = ModelService.load()
    raw = golden[RAW_INPUT_FEATURES].copy()
    raw.iloc[:5, 3] = np.nan
    raw.iloc[5:8, 10] = 1e7
    ref = svc.preprocessor.transform(raw)
    ref_scores = svc.model.predict_proba(ref)[:, 1]
    fast_scores = svc.score_array(raw.to_numpy())["fraud_score"]
    assert np.allclose(ref_scores, fast_scores, atol=1e-12)


def test_batch_cli_preserves_ids_and_scores(golden, tmp_path):
    inp = tmp_path / "in.csv"; out = tmp_path / "out.csv"
    df = golden.drop(columns="expected_score").copy()
    df.loc[3, "Amount"] = -10          # invalid -> REJECTED, not silently scored
    df["V5"] = df["V5"].astype(object)
    df.loc[4, "V5"] = "garbage"         # non-numeric -> imputed with warning
    df.to_csv(inp, index=False)
    assert predict_batch.main(["--input", str(inp), "--output", str(out), "--chunk-size", "7"]) == 0
    res = pd.read_csv(out)
    assert list(res["transaction_id"]) == list(df["transaction_id"])
    assert res.loc[3, "status"] == "REJECTED" and pd.isna(res.loc[3, "fraud_score"])
    assert "V5" in res.loc[4, "warnings"]
    ok = res["status"] == "SCORED"
    ok.loc[4] = False
    assert np.allclose(res.loc[ok, "fraud_score"], golden.loc[ok, "expected_score"], atol=1e-12)


def test_batch_cli_rejects_bad_schema(tmp_path):
    inp = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1]}).to_csv(inp, index=False)
    assert predict_batch.main(["--input", str(inp), "--output", str(tmp_path / "o.csv")]) == 2

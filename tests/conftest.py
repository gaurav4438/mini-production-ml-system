import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PREDICTION_LOG", "0")  # keep test runs from writing logs

GOLDEN = ROOT / "tests" / "fixtures" / "golden_sample.csv"


@pytest.fixture(scope="session")
def golden() -> pd.DataFrame:
    return pd.read_csv(GOLDEN)


@pytest.fixture()
def payload(golden) -> dict:
    row = golden.iloc[0].drop("expected_score").to_dict()
    return {k: (str(v) if k == "transaction_id" else float(v)) for k, v in row.items()}


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from serving.app import app
    with TestClient(app) as c:
        yield c

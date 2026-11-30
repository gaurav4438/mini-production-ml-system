import json

from serving.app import STATE


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["fallback_available"]


def test_metadata(client):
    m = client.get("/metadata").json()
    assert m["model_version"] and 0 < m["decision_threshold"] < 1


def test_predict_known_fraud(client, golden, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["scoring_path"] == "model"
    assert abs(body["fraud_score"] - golden.iloc[0]["expected_score"]) < 1e-9
    assert body["is_fraud"] is True and body["decision"] == "REVIEW"
    assert "x-request-id" in r.headers


def test_malformed_json_returns_422(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "invalid_payload"


def test_wrong_types_return_structured_422(client, payload):
    r = client.post("/predict", json={**payload, "Amount": "lots", "extra": 1})
    assert r.status_code == 422
    locs = {tuple(d["loc"]) for d in r.json()["detail"]}
    assert ("body", "Amount") in locs and ("body", "extra") in locs


def test_nan_token_rejected(client, payload):
    raw = json.dumps(payload).replace(str(payload["V1"]), "NaN", 1)
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_missing_feature_imputed_with_warning(client, payload):
    payload.pop("V3"); payload.pop("Time")
    body = client.post("/predict", json=payload).json()
    assert any(w.startswith("imputed_train_median") and "V3" in w and "Time" in w for w in body["warnings"])


def test_extreme_outlier_clipped_with_warning(client, payload):
    body = client.post("/predict", json={**payload, "V14": 1e5}).json()
    assert 0 <= body["fraud_score"] <= 1
    assert any("clipped_to_train_range" in w and "V14" in w for w in body["warnings"])


def test_batch_endpoint(client, golden):
    txs = [{k: (str(v) if k == "transaction_id" else float(v)) for k, v in r.items()}
           for r in golden.drop(columns="expected_score").to_dict("records")]
    body = client.post("/predict/batch", json={"transactions": txs}).json()
    assert body["n"] == len(golden)
    got = [p["fraud_score"] for p in body["predictions"]]
    assert max(abs(a - b) for a, b in zip(got, golden["expected_score"])) < 1e-9


def test_fallback_when_model_unavailable(client, payload):
    svc = STATE["svc"]
    svc.force_fallback = True
    try:
        assert client.get("/health").json()["status"] == "degraded"
        body = client.post("/predict", json=payload).json()
        assert body["scoring_path"] == "fallback_rule"
    finally:
        svc.force_fallback = False


def test_fallback_when_model_raises(client, payload, monkeypatch):
    svc = STATE["svc"]

    def boom(*a, **k):
        raise RuntimeError("simulated booster crash")

    monkeypatch.setattr(svc.model.booster_, "predict", boom)
    body = client.post("/predict", json=payload).json()
    assert body["scoring_path"] == "fallback_rule"


import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import app  # noqa: E402


@pytest.fixture()
def isolated_state():
    """Run a second app lifecycle without disturbing the session-scoped client."""
    saved = dict(STATE)
    yield
    STATE.clear(); STATE.update(saved)


def test_unhandled_error_returns_structured_500(isolated_state, payload, monkeypatch):
    with TestClient(app, raise_server_exceptions=False) as c:
        monkeypatch.setattr(STATE["svc"], "score_array", lambda *a, **k: 1 / 0)
        r = c.post("/predict", json=payload)
    assert r.status_code == 500
    body = r.json()
    assert body["error"] == "internal_error" and body["request_id"] and "Traceback" not in body["detail"]


def test_hard_failure_returns_503_instead_of_crashing(isolated_state, payload, monkeypatch):
    from serving import app as app_module

    def broken(*a, **k):
        raise FileNotFoundError("fallback_rule.json unreadable")

    monkeypatch.setattr(app_module.ModelService, "load", broken)
    with TestClient(app) as c:                       # service still starts
        assert c.get("/health").status_code == 503
        r = c.post("/predict", json=payload)
        assert r.status_code == 503 and r.json()["error"] == "unavailable"
        assert c.post("/predict/batch", json={"transactions": [payload]}).status_code == 503

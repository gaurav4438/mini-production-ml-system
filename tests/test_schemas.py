import math

import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, Transaction


def test_valid_payload(payload):
    t = Transaction(**payload)
    assert t.transaction_id == payload["transaction_id"]


@pytest.mark.parametrize("field,value", [
    ("Amount", -1.0), ("Amount", 2e6), ("Amount", math.nan), ("V1", math.inf),
    ("V2", "not-a-number"), ("Time", -5.0), ("transaction_id", ""), ("transaction_id", "bad id!"),
])
def test_rejects_bad_values(payload, field, value):
    with pytest.raises(ValidationError):
        Transaction(**{**payload, field: value})


def test_rejects_unknown_field(payload):
    with pytest.raises(ValidationError):
        Transaction(**payload, customer_email="x@y.z")


def test_amount_is_required(payload):
    payload.pop("Amount")
    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_some_missing_pca_features_allowed(payload):
    for i in range(1, 10):
        payload.pop(f"V{i}")
    assert Transaction(**payload).V1 is None


def test_too_many_missing_pca_features_rejected(payload):
    for i in range(1, 16):
        payload.pop(f"V{i}")
    with pytest.raises(ValidationError, match="at least 14"):
        Transaction(**payload)


def test_batch_limits(payload):
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[payload] * 1001)
    assert len(BatchRequest(transactions=[payload] * 3).transactions) == 3

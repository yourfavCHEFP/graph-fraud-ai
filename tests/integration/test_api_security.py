"""API key and rate-limit behaviour of the real app object.

`test_api.py` covers *what* `/predict` returns; these cover *who is allowed
to ask*. The middleware reads its configuration from the environment on each
request, so `monkeypatch` is enough -- no app rebuild, and the shipped
defaults stay what a deployment would actually run.
"""

import pytest
from fastapi.testclient import TestClient

from deployment.fastapi import security
from deployment.fastapi.app import app

TRANSACTION = {"transaction_id": 2987000}


@pytest.fixture
def client():
    security.reset_rate_limits()
    with TestClient(app) as test_client:
        yield test_client
    security.reset_rate_limits()


def test_probes_stay_open_with_a_key_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")

    assert client.get("/health").status_code == 200
    # /ready is let through by the middleware; whether it reports 200 or 503
    # is the model's state, not the caller's credentials.
    assert client.get("/ready").status_code != 401


def test_predict_requires_the_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")

    assert client.post("/predict", json=TRANSACTION).status_code == 401


def test_predict_rejects_a_wrong_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")

    response = client.post("/predict", json=TRANSACTION, headers={"x-api-key": "nope"})

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key."}


def test_predict_accepts_the_configured_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")

    response = client.post("/predict", json=TRANSACTION, headers={"x-api-key": "secret"})

    assert response.status_code == 200
    assert response.json()["transaction_id"] == 2987000


def test_unconfigured_key_leaves_the_api_open(client, monkeypatch):
    """Deliberate: local dev, the test suite and the demo Space set no key.

    The server logs one warning naming the risk (see the deployment runbook).
    """
    monkeypatch.delenv("API_KEY", raising=False)

    assert client.post("/predict", json=TRANSACTION).status_code == 200


def test_limiter_returns_429_and_names_the_retry_window(client, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")

    assert client.post("/predict", json=TRANSACTION).status_code == 200
    throttled = client.post("/predict", json=TRANSACTION)

    assert throttled.status_code == 429
    assert throttled.headers["Retry-After"] == "60"
    assert throttled.json() == {"detail": "Rate limit exceeded."}

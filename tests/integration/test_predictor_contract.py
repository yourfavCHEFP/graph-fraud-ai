"""Integration tests for the predictor and HTTP API against real artifacts.

Serving no longer loads the graph or runs a forward pass: the pass happens
offline in ``scripts/precompute_probabilities.py`` and the predictor loads that
payload. These tests pin the resulting contract:

* the served value is the probability recorded in the artifact, addressed by
  an IEEE-CIS ``TransactionID`` rather than a graph node index;
* the checkpoint's ``validation_threshold`` is authoritative, and
  ``FRAUD_THRESHOLD_OVERRIDE`` is the only thing that replaces it;
* ids that are not transactions are rejected -- including graph node indices
  belonging to entity nodes (card, device, address, email), which have no
  ``TransactionID`` at all;
* the HTTP layer returns 200 for a known transaction and 400 for anything else.
"""

import pytest
from fastapi.testclient import TestClient

from deployment.fastapi import app as fastapi_app
from src.config import Settings
from src.inference.errors import ArtifactMissingError
from src.inference.predictor import FraudPredictor

# Node index 0 in the served mapping; cross-checked against the artifact below.
TRANSACTION_ID = 2987000
UNKNOWN_TRANSACTION_ID = 99_999_999


@pytest.fixture(scope="session")
def predictor():
    try:
        return FraudPredictor.from_artifacts()
    except ArtifactMissingError as exc:
        pytest.skip(f"production artifacts unavailable: {exc}")


@pytest.fixture
def real_api_client(monkeypatch, predictor):
    class LoadedPredictor:
        @classmethod
        def from_artifacts(cls):
            return predictor

    monkeypatch.setattr(fastapi_app, "FraudPredictor", LoadedPredictor)

    with TestClient(fastapi_app.app) as client:
        yield client


def test_predictor_covers_every_graph_node(predictor, graph):
    assert predictor.node_count == int(graph.x.shape[0])
    assert predictor.transaction_count == int(graph.transaction_mask.sum())
    assert predictor.probabilities.shape == (predictor.node_count,)
    assert float(predictor.probabilities.min()) >= 0.0
    assert float(predictor.probabilities.max()) <= 1.0


def test_threshold_comes_from_the_checkpoint(predictor, checkpoint):
    assert predictor.threshold == pytest.approx(float(checkpoint["validation_threshold"]))


def test_threshold_override_replaces_the_checkpoint_value(monkeypatch):
    monkeypatch.setenv("FRAUD_THRESHOLD_OVERRIDE", "0.5")

    try:
        overridden = FraudPredictor.from_artifacts(settings=Settings.from_env())
    except ArtifactMissingError as exc:
        pytest.skip(f"production artifacts unavailable: {exc}")

    assert overridden.threshold == pytest.approx(0.5)


def test_response_reports_the_precomputed_probability(predictor):
    node_index = predictor.node_index_for(TRANSACTION_ID)
    expected = float(predictor.probabilities[node_index].item())

    response = predictor.predict_transaction(TRANSACTION_ID)

    assert response.transaction_id == TRANSACTION_ID
    assert response.fraud_probability == pytest.approx(expected, abs=1e-6)
    assert response.threshold == pytest.approx(predictor.threshold, abs=1e-6)
    assert response.model == predictor.model_name
    assert response.prediction == ("fraud" if expected >= predictor.threshold else "legitimate")


def test_explanation_is_rule_based_and_matches_the_prediction(predictor):
    response = predictor.predict_transaction(TRANSACTION_ID)
    explanation = response.explanation

    assert explanation.risk_level == ("high" if response.prediction == "fraud" else "low")
    assert explanation.risk_factors

    context = explanation.graph_context
    assert context.transaction_id == TRANSACTION_ID
    assert context.neighbor_count == len(context.neighbors)
    assert all(0 <= neighbor < predictor.node_count for neighbor in context.neighbors)


def test_unknown_transaction_ids_are_rejected(predictor):
    for candidate in (-1, 1, UNKNOWN_TRANSACTION_ID):
        with pytest.raises(ValueError):
            predictor.predict_transaction(candidate)


def test_entity_node_indices_are_not_transactions(predictor, graph):
    """A node index past the transaction block must not score anything.

    This is the defect the audit found: the old predictor indexed probabilities
    by raw node position, so a card/device/address node returned a fraud
    probability as if it were a transaction. Entity nodes have no
    ``TransactionID`` in the served mapping, so those indices are rejected.
    """
    transaction_count = int(graph.transaction_mask.sum())

    assert transaction_count < predictor.node_count, "graph has no entity nodes to test"

    for entity_index in (transaction_count, predictor.node_count - 1):
        assert not bool(graph.transaction_mask[entity_index])
        with pytest.raises(ValueError):
            predictor.predict_transaction(entity_index)


def test_last_transaction_node_is_still_predictable(predictor):
    last_transaction = int(predictor.transaction_ids[-1].item())

    assert predictor.predict_transaction(last_transaction).transaction_id == last_transaction


def test_api_serves_real_predictions(real_api_client, predictor):
    ready = real_api_client.get("/ready")
    assert ready.status_code == 200

    response = real_api_client.post("/predict", json={"transaction_id": TRANSACTION_ID})

    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == TRANSACTION_ID
    assert body["threshold"] == pytest.approx(predictor.threshold, abs=1e-6)
    assert body["prediction"] == predictor.predict_transaction(TRANSACTION_ID).prediction


def test_api_rejects_unknown_ids(real_api_client):
    response = real_api_client.post("/predict", json={"transaction_id": UNKNOWN_TRANSACTION_ID})

    assert response.status_code == 400

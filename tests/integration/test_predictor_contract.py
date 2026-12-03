"""Integration tests for the predictor and HTTP API against real artifacts.

The predictor performs one full-graph GraphSAGE forward pass at startup and
then answers ``/predict`` from the precomputed probability tensor. These tests
pin that shape (the served value must be the one computed at load time), plus
the behaviour the deployment docs promise:

* the checkpoint's own ``validation_threshold`` is authoritative, and the
  ``FRAUD_THRESHOLD_OVERRIDE`` env var is the only thing that replaces it;
* out-of-range transaction ids are rejected;
* explanations stay rule-based and self-consistent with the prediction.

They are skipped when the artifacts are absent, so a fresh clone without Git
LFS content is not reported as a failure.
"""

import pytest
from fastapi.testclient import TestClient

from deployment.fastapi import app as fastapi_app
from src.config import Settings
from src.inference.errors import ArtifactMissingError
from src.inference.predictor import FraudPredictor

TRANSACTION_ID = 12345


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
    num_nodes = graph.x.shape[0]

    assert predictor.num_nodes == num_nodes
    assert predictor.probabilities.shape == (num_nodes,)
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
    response = predictor.predict_transaction(TRANSACTION_ID)
    expected = float(predictor.probabilities[TRANSACTION_ID].item())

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
    assert all(0 <= neighbor < predictor.num_nodes for neighbor in context.neighbors)


def test_out_of_range_ids_are_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict_transaction(-1)

    with pytest.raises(ValueError):
        predictor.predict_transaction(predictor.num_nodes)


def test_last_transaction_node_is_still_predictable(predictor, graph):
    last_transaction = int(graph.transaction_mask.sum()) - 1

    assert bool(graph.transaction_mask[last_transaction])
    assert predictor.predict_transaction(last_transaction).transaction_id == last_transaction


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known defect scheduled for the API/deployment phase: predict_transaction "
        "indexes probabilities by raw node position, so an id past the transaction "
        "block scores a card/device/address node as if it were a transaction. The "
        "fix is to keep transaction_mask on the predictor and raise the same "
        "ValueError the range check already raises. Remove this marker with that fix."
    ),
)
def test_entity_nodes_are_not_served_as_transactions(predictor, graph):
    transaction_count = int(graph.transaction_mask.sum())
    entity_node = transaction_count

    assert entity_node < predictor.num_nodes, "graph has no entity nodes to test"
    assert not bool(graph.transaction_mask[entity_node])

    with pytest.raises(ValueError):
        predictor.predict_transaction(entity_node)


def test_api_serves_real_predictions(real_api_client, predictor):
    ready = real_api_client.get("/ready")
    assert ready.status_code == 200

    response = real_api_client.post("/predict", json={"transaction_id": TRANSACTION_ID})

    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == TRANSACTION_ID
    assert body["threshold"] == pytest.approx(predictor.threshold, abs=1e-6)
    assert body["prediction"] == predictor.predict_transaction(TRANSACTION_ID).prediction


def test_api_rejects_out_of_range_ids(real_api_client, predictor):
    response = real_api_client.post("/predict", json={"transaction_id": predictor.num_nodes})

    assert response.status_code == 400

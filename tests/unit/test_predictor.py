"""Unit tests for the predictor's id translation, without touching artifacts.

These build a ``FraudPredictor`` by hand, so they run without the committed
artifacts and pin the lookup rules that the integration tests exercise against
the real model:

* a request names an IEEE-CIS ``TransactionID``, not a graph node index;
* ids outside the transaction mapping are rejected -- including graph node
  indices that belong to entity nodes.
"""

import pytest
import torch

from src.inference.predictor import FraudPredictor


def make_predictor(threshold: float = 0.5) -> FraudPredictor:
    """Three transactions at node indices 0..2; node index 3 is an entity node."""
    return FraudPredictor(
        probabilities=torch.tensor([0.1, 0.9, 0.5, 0.75], dtype=torch.float32),
        neighbor_index=torch.full((4, 5), -1, dtype=torch.int32),
        transaction_ids=torch.tensor([1001, 1002, 1003], dtype=torch.int64),
        threshold=threshold,
        model_name="test-model",
        feature_pipeline_version="test",
    )


def test_predictor_imports():
    assert FraudPredictor is not None


def test_transaction_id_translates_to_node_index():
    predictor = make_predictor()

    assert predictor.node_index_for(1002) == 1
    assert predictor.transaction_count == 3
    assert predictor.node_count == 4


def test_prediction_uses_the_translated_probability():
    response = make_predictor().predict_transaction(1002)

    assert response.transaction_id == 1002
    assert response.fraud_probability == pytest.approx(0.9)
    assert response.prediction == "fraud"
    assert response.model == "test-model"


def test_threshold_comparison_is_inclusive():
    # Node 1003 has probability exactly 0.5, which is exact in float32, so this
    # pins ">= threshold is fraud" without a rounding tie at the boundary.
    response = make_predictor(threshold=0.5).predict_transaction(1003)

    assert response.fraud_probability == pytest.approx(0.5)
    assert response.prediction == "fraud"


@pytest.mark.parametrize("candidate", [999, 1000, 1004, -1, 3])
def test_unknown_ids_are_rejected(candidate):
    """``3`` is a valid node index but an entity node, so it has no id here."""
    with pytest.raises(ValueError):
        make_predictor().predict_transaction(candidate)

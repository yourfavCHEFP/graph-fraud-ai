import pytest
import torch

from src.training.class_weights import calculate_class_weights


def test_calculate_class_weights_applies_sqrt_and_cap():
    labels = torch.tensor([0, 0, 0, 0, 1])

    weights = calculate_class_weights(labels, "cpu")

    assert weights.tolist() == pytest.approx([1.0, 2.0])


def test_calculate_class_weights_rejects_no_fraud_labels():
    with pytest.raises(ValueError, match="without fraud labels"):
        calculate_class_weights(torch.tensor([0, 0]), "cpu")

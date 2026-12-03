"""Human readable fraud reasoning layer."""

from src.explainability.model_explainer import explain_prediction


def build_fraud_explanation(neighbors, transaction_id, probability, threshold):
    """Rule-based explanation for one prediction.

    ``neighbors`` are graph node indices stored for this transaction;
    ``transaction_id`` is the caller's IEEE-CIS id, echoed back unchanged so a
    response never presents an internal node index as if it were an id.
    """
    return {
        **explain_prediction(probability, threshold),
        "graph_context": {
            "transaction_id": int(transaction_id),
            "neighbor_count": int(len(neighbors)),
            "neighbors": [int(node) for node in neighbors],
        },
    }

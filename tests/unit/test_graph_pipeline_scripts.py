"""Unit tests for the graph pipeline scripts that rebuild derived artifacts.

Covers the two producers added for the previously unscripted steps:
- scripts/build_node_features.py  (fraud_graph.pkl -> node_features.parquet)
- scripts/build_graph_features.py (features + node graph stats -> graph features)

Both are exercised on a tiny hand-built graph so the expected degree and
entity-count values are checkable by hand.
"""

import importlib.util
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


node_features_module = _load("build_node_features")
graph_features_module = _load("build_graph_features")


def build_graph() -> nx.Graph:
    """Two transactions sharing one card; the second also has an email."""
    graph = nx.Graph()
    graph.add_node("transaction_1", type="Transaction", isFraud=0, amount=10.0)
    graph.add_node("transaction_2", type="Transaction", isFraud=1, amount=30.0)
    graph.add_node("card_A", type="Card")
    graph.add_node("email_x", type="Email")
    graph.add_edge("card_A", "transaction_1", relation="card_transaction")
    graph.add_edge("card_A", "transaction_2", relation="card_transaction")
    graph.add_edge("email_x", "transaction_2", relation="email_transaction")
    return graph


def test_build_node_features_degree_and_entity_counts():
    frame = node_features_module.build_node_features(build_graph())
    rows = frame.set_index("node_id")

    assert list(frame.columns) == node_features_module.COLUMNS
    # Transactions are inserted first, entities after.
    assert list(frame.node_id) == [
        "transaction_1",
        "transaction_2",
        "card_A",
        "email_x",
    ]

    first = rows.loc["transaction_1"]
    assert first["degree"] == 1
    assert first["transaction_entity_count"] == 1
    assert first["card_degree"] == 2
    assert first["email_degree"] == 0

    second = rows.loc["transaction_2"]
    assert second["degree"] == 2
    assert second["transaction_entity_count"] == 2
    assert second["email_degree"] == 1

    assert rows.loc["card_A"]["degree"] == 2
    assert rows.loc["card_A"]["node_type_id"] == node_features_module.NODE_TYPES.index("Card")
    assert rows.loc["card_A"]["transaction_entity_count"] == 0


def test_build_node_features_logs_amount():
    frame = node_features_module.build_node_features(build_graph())
    rows = frame.set_index("node_id")
    assert rows.loc["transaction_1"]["log_transaction_amount"] == pytest.approx(2.3978952728)
    assert rows.loc["card_A"]["log_transaction_amount"] == 0.0


def test_build_graph_features_joins_graph_columns():
    features = pd.DataFrame({"TransactionID": [1, 2], "isFraud": [0, 1], "amount": [10.0, 30.0]})
    node_features = node_features_module.build_node_features(build_graph())

    merged = graph_features_module.build_graph_features(features, node_features)

    assert list(merged.TransactionID) == [1, 2]
    assert list(merged.degree) == [1, 2]
    assert list(merged.transaction_entity_count) == [1, 2]
    assert merged.degree.dtype == "int64"
    # No label-derived columns are produced.
    assert "fraud_neighbor_count" not in merged.columns
    assert "fraud_neighbor_ratio" not in merged.columns


def test_build_graph_features_rejects_transactions_missing_from_graph():
    features = pd.DataFrame({"TransactionID": [1, 999], "isFraud": [0, 1]})
    node_features = node_features_module.build_node_features(build_graph())

    with pytest.raises(ValueError, match="have no node in the graph"):
        graph_features_module.build_graph_features(features, node_features)

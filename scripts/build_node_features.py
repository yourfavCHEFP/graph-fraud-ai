"""Rebuild data/graph/node_features.parquet from the NetworkX fraud graph.

This was the one artifact in the graph pipeline with no producer in the repo:
the committed parquet was the model's input table, but nothing could regenerate
it. It is fully derivable from data/graph/fraud_graph.pkl, which carries each
transaction's amount and every edge.

Rows are emitted in graph insertion order, which is what the committed artifact
uses: graph_builder.py adds every transaction node first, then each entity node
as it is first encountered while walking transactions. Node index therefore
matches the row index in this table.

Per transaction:
- degree                   neighbours in the bipartite graph (entity nodes)
- transaction_entity_count distinct entity *types* attached
- log_transaction_amount   log1p(amount) stored on the transaction node
- card_degree, email_degree, device_degree, address_degree
                           degree of the attached entity of that type, else 0

Entity rows carry only their own degree; the transaction-specific columns are 0.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GRAPH = "data/graph/fraud_graph.pkl"
DEFAULT_OUTPUT = "data/graph/node_features.parquet"

NODE_TYPES = ["Transaction", "Card", "Email", "Device", "Address"]
ENTITY_COLUMNS = {
    "Card": "card_degree",
    "Email": "email_degree",
    "Device": "device_degree",
    "Address": "address_degree",
}

COLUMNS = [
    "node_id",
    "node_type",
    "node_type_id",
    "degree",
    "transaction_entity_count",
    "log_transaction_amount",
    "card_degree",
    "email_degree",
    "device_degree",
    "address_degree",
]


def build_node_features(graph) -> pd.DataFrame:
    records = []

    for node_id, attributes in graph.nodes(data=True):
        node_type = attributes["type"]
        if node_type not in NODE_TYPES:
            continue

        record = {
            "node_id": node_id,
            "node_type": node_type,
            "node_type_id": NODE_TYPES.index(node_type),
            "degree": graph.degree(node_id),
            "transaction_entity_count": 0,
            "log_transaction_amount": 0.0,
            "card_degree": 0,
            "email_degree": 0,
            "device_degree": 0,
            "address_degree": 0,
        }

        if node_type == "Transaction":
            amount = attributes.get("amount", 0.0)
            if amount is None or np.isnan(amount):
                amount = 0.0

            entity_types = set()
            for neighbour in graph.neighbors(node_id):
                neighbour_type = graph.nodes[neighbour]["type"]
                if neighbour_type in ENTITY_COLUMNS:
                    entity_types.add(neighbour_type)
                    record[ENTITY_COLUMNS[neighbour_type]] = graph.degree(neighbour)

            record["transaction_entity_count"] = len(entity_types)
            record["log_transaction_amount"] = float(np.log1p(amount))

        records.append(record)

    if not records:
        return pd.DataFrame(columns=COLUMNS)

    return pd.DataFrame(records)[COLUMNS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default=DEFAULT_GRAPH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args(argv)

    graph_path = Path(args.graph)
    if not graph_path.is_absolute():
        graph_path = ROOT / graph_path

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and not args.force:
        print(f"Refusing to overwrite {output} (pass --force)")
        return 2

    print(f"Loading graph: {graph_path}")
    # Safe pickle: fraud_graph.pkl is written locally by src/graph/graph_builder.py
    # as a repo build artifact. It is never fetched or accepted from a third party.
    with graph_path.open("rb") as handle:
        graph = pickle.load(handle)
    print(f"Nodes: {graph.number_of_nodes()}  Edges: {graph.number_of_edges()}")

    frame = build_node_features(graph)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)

    print(f"\nSaved: {output}")
    print(f"Shape: {frame.shape}")
    print(frame["node_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rebuild data/processed/train_graph_features.parquet.

Joins the transaction-level graph statistics onto the engineered feature table:

    data/processed/train_features.parquet   (engineered features)
  + data/graph/node_features.parquet        (per-node graph statistics)
  -> data/processed/train_graph_features.parquet

The result is the feature table with each transaction's graph position attached,
and it is the labels/TransactionDT carrier that build_graph.py,
precompute_probabilities.py and prepare_gnn_dataset.py read.

Why only two graph columns are produced
---------------------------------------
The previous artifact carried degree, transaction_entity_count and two more:
fraud_neighbor_count and fraud_neighbor_ratio. Those two were never actually
computed -- all 590,540 rows were 0.0 -- and in any case derive from the target
(how many of a transaction's neighbours are fraudulent), which is target
leakage when attached to the training features. They are deliberately not
reproduced here.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_FEATURES = "data/processed/train_features.parquet"
DEFAULT_NODE_FEATURES = "data/graph/node_features.parquet"
DEFAULT_OUTPUT = "data/processed/train_graph_features.parquet"

GRAPH_COLUMNS = ["degree", "transaction_entity_count"]


def build_graph_features(features: pd.DataFrame, node_features: pd.DataFrame) -> pd.DataFrame:
    transactions = node_features[node_features["node_type"] == "Transaction"]
    transactions = transactions[["node_id", *GRAPH_COLUMNS]].copy()
    transactions["TransactionID"] = transactions["node_id"].str.removeprefix("transaction_")
    transactions["TransactionID"] = pd.to_numeric(transactions["TransactionID"])

    merged = features.merge(
        transactions[["TransactionID", *GRAPH_COLUMNS]],
        on="TransactionID",
        how="left",
        validate="one_to_one",
    )

    if merged[GRAPH_COLUMNS].isna().any().any():
        missing = int(merged["degree"].isna().sum())
        raise ValueError(f"{missing} transactions have no node in the graph")

    merged[GRAPH_COLUMNS] = merged[GRAPH_COLUMNS].astype("int64")
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--node-features", default=DEFAULT_NODE_FEATURES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args(argv)

    def resolve(path: str) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else ROOT / candidate

    output = resolve(args.output)
    if output.exists() and not args.force:
        print(f"Refusing to overwrite {output} (pass --force)")
        return 2

    print(f"Loading features: {resolve(args.features)}")
    features = pd.read_parquet(resolve(args.features))
    print(f"  shape: {features.shape}")

    print(f"Loading node features: {resolve(args.node_features)}")
    node_features = pd.read_parquet(resolve(args.node_features))
    print(f"  shape: {node_features.shape}")

    merged = build_graph_features(features, node_features)

    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output, index=False)

    print(f"\nSaved: {output}")
    print(f"Shape: {merged.shape}")
    print(merged[GRAPH_COLUMNS].describe().T[["mean", "min", "max"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

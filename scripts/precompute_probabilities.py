"""Precompute per-node fraud probabilities so serving needs no graph.

Why this exists: the serving path used to load the 105 MB graph and run one
full-graph GraphSAGE forward pass at startup, peaking at ~2.4 GB RSS -- more
than a 512 MB instance has, so the service was killed before ``/ready`` could
pass. Freeing tensors *after* the forward pass cannot lower the peak, so the
whole computation moves here, offline, once per artifact change.

Outputs (``models/production/``):

``probabilities.pt``
    ``weights_only=True``-safe payload: probabilities, transaction mask,
    neighbour matrix, transaction ids and the provenance metadata that ties
    them to the graph and checkpoint they were computed from.
``transaction_mask.npy``
    ``bool[num_nodes]`` -- which node indices are transactions.
``node_index_to_transaction_id.parquet``
    ``node_index -> TransactionID`` for the transaction block.

Inputs (not all of them are in a fresh clone):

``models/production/graphsage_improved.pt``      committed
``data/graph/fraud_graph_ready.pt``              committed, Git LFS
``data/processed/train_graph_features.parquet``  gitignored: labels + ids

That last file is what supplies IEEE-CIS ``TransactionID``; the graph itself
only carries ``transaction_dt`` and ``y``. Its row order is verified against
the graph before anything is written, because the node index ->
``TransactionID`` mapping depends on it exactly.

Usage::

    python scripts/precompute_probabilities.py
    python scripts/precompute_probabilities.py --force
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.explainability.graph_explainer import build_neighbor_index  # noqa: E402
from src.features.graph_features import build_graph_features, get_feature_names  # noqa: E402
from src.inference.artifacts import (  # noqa: E402
    resolve_artifact_paths,
    sha256_file,
)
from src.inference.contracts import RegistryDocument  # noqa: E402
from src.models.gnn_model import FraudGraphSAGE  # noqa: E402

SCHEMA_VERSION = 1
NEIGHBOR_LIMIT = 5
TRANSACTION_DATA_PATH = Path("data/processed/train_graph_features.parquet")


def transaction_id_map(graph, count: int) -> pd.DataFrame:
    """``node_index -> TransactionID``, with the graph's own order asserted.

    The transaction block occupies node indices ``[0, count)``. The parquet's
    row order is only a valid mapping if the graph's ``transaction_dt`` and
    ``y`` agree with it element-wise; anything else means the two artifacts
    came from different runs, so refuse rather than emit a wrong mapping.
    """
    transactions = pd.read_parquet(ROOT / TRANSACTION_DATA_PATH)

    if not bool(graph.transaction_mask[:count].all()):
        raise ValueError("transaction block is not the first .sum() node indices")
    if bool(graph.transaction_mask[count:].any()):
        raise ValueError("transaction_mask marks nodes after the transaction block")

    if len(transactions) != count:
        raise ValueError(f"parquet has {len(transactions)} rows, graph has {count} transactions")

    parquet_dt = transactions["TransactionDT"].to_numpy(dtype=np.float64)
    graph_dt = graph.transaction_dt[:count].numpy().astype(np.float64)
    if not np.array_equal(parquet_dt, graph_dt):
        raise ValueError("TransactionDT order differs between parquet and graph")

    parquet_y = transactions["isFraud"].to_numpy(dtype=np.int64)
    graph_y = graph.y[:count].numpy().astype(np.int64)
    if not np.array_equal(parquet_y, graph_y):
        raise ValueError("isFraud order differs between parquet and graph")

    ids = transactions["TransactionID"].to_numpy(dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("TransactionID values are not unique")

    return pd.DataFrame({"node_index": np.arange(count, dtype=np.int64), "TransactionID": ids})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    registry = RegistryDocument.model_validate(json.loads(settings.model_registry_path.read_text()))
    paths = resolve_artifact_paths(settings, registry)

    graph_path = paths["graph"]
    checkpoint_path = paths["checkpoint"]
    output_path = paths["probabilities"]

    for path in (graph_path, checkpoint_path, ROOT / TRANSACTION_DATA_PATH):
        if not path.exists():
            print(f"Required input missing: {path}")
            return 1

    if output_path.exists() and not args.force:
        print(f"Refusing to overwrite {output_path} (pass --force)")
        return 2

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)

    expected_names = list(get_feature_names())
    if list(checkpoint["feature_names"]) != expected_names:
        raise ValueError("checkpoint feature_names differ from the current feature pipeline")

    features = build_graph_features(graph)
    input_dim = int(checkpoint["input_dim"])
    if features.shape[1] != input_dim:
        raise ValueError(
            f"graph feature dim {features.shape[1]} != checkpoint input_dim {input_dim}"
        )

    model = FraudGraphSAGE(
        input_dim=input_dim,
        hidden_dim=checkpoint["hidden_dim"],
        output_dim=2,
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    normalized = (features - checkpoint["normalization_mean"]) / checkpoint["normalization_std"]

    print(f"Running one full-graph forward pass over {graph.x.shape[0]:,} nodes...")
    with torch.no_grad():
        logits = model(normalized, graph.edge_index)
        probabilities = torch.softmax(logits, dim=1)[:, 1].to(torch.float32)

    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("forward pass produced non-finite probabilities")
    if float(probabilities.min()) < 0.0 or float(probabilities.max()) > 1.0:
        raise ValueError("forward pass produced probabilities outside [0, 1]")

    num_nodes = int(graph.x.shape[0])
    mask = graph.transaction_mask.to(torch.bool)
    transaction_count = int(mask.sum())

    mapping = transaction_id_map(graph, transaction_count)
    neighbor_index = build_neighbor_index(graph.edge_index, num_nodes, NEIGHBOR_LIMIT)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "probabilities": probabilities.contiguous(),
        "transaction_mask": mask.contiguous(),
        "neighbor_index": neighbor_index,
        "transaction_ids": torch.from_numpy(mapping["TransactionID"].to_numpy()),
        "input_dim": input_dim,
        "feature_names": expected_names,
        "feature_pipeline_version": str(checkpoint.get("feature_pipeline_version", "unknown")),
        "validation_threshold": float(checkpoint["validation_threshold"]),
        "neighbor_limit": NEIGHBOR_LIMIT,
        "graph_sha256": f"sha256:{sha256_file(graph_path)}",
        "checkpoint_sha256": f"sha256:{sha256_file(checkpoint_path)}",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    np.save(paths["transaction_mask"], mask.numpy())
    mapping.to_parquet(paths["node_index_map"], index=False)

    print(f"\nNodes: {num_nodes:,} | transactions: {transaction_count:,}")
    print(f"Saved {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved {paths['transaction_mask']} and {paths['node_index_map']}")
    print("Update models/registry/model_registry.json artifact_hashes before committing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
